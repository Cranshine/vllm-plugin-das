# SPDX-License-Identifier: Apache-2.0
"""Qwen4 CT W4A8 DeepEP auto: HT for prefill/mixed, LL for pure decode.

The two complete DeepEP/DeepGEMM kernels are built once (HT contiguous and
LL masked) and share the same HCU DeepEP auto buffer.  The per-forward
delegate is selected by :func:`choose_deepep_auto_low_latency`; the method
itself does not depend on DeepEP internals beyond the existing prepare/expert
interfaces ("DeepEP provides interfaces only").
"""

from __future__ import annotations

import copy
import logging

import torch
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

from ..moe.ct_w4a8_runtime import (
    get_ops,
    make_experts,
    make_prepare,
    validate_ops,
)
from ..qwen4.deepep_auto import (
    AUTO_BACKEND,
    choose_deepep_auto_low_latency,
    deep_auto_hook_report,
    engine_auto_ll_capacity,
    validate_auto_graph_mode,
)
from .ct_w4a8_weights import PackedCTWeights

logger = logging.getLogger(__name__)
_LOGGED_CAPACITIES: set[tuple[object, ...]] = set()


class HcuCTW4A8AutoMoEMethod(FusedMoEMethodBase):
    """Build both CT DeepEP delegates and choose HT/LL per forward."""

    def __init__(self, weight, activation, moe, config):
        super().__init__(moe)
        from .ct_w4a8 import _schema

        if not _schema(weight, activation):
            raise ValueError(
                "HCU CT W4A8 requires symmetric static channel INT4 and "
                "dynamic token INT8"
            )
        if (
            moe.moe_backend != "deep_gemm"
            or moe.has_bias
            or moe.in_dtype != torch.bfloat16
            or not moe.is_act_and_mul
            or getattr(moe.activation, "value", moe.activation) != "silu"
        ):
            raise ValueError(
                "HCU CT W4A8 requires BF16 gated SiLU, DeepGEMM and no "
                "expert bias"
            )
        if moe.swiglu_alpha not in (None, 1.0) or moe.swiglu_beta not in (
            None,
            0.0,
        ):
            raise ValueError("HCU CT W4A8 requires standard SwiGLU alpha/beta")
        from vllm.config import get_current_vllm_config_or_none

        from ..qwen4.deepep_auto import marker_from_config

        config_now = get_current_vllm_config_or_none()
        marker = marker_from_config(config_now) or marker_from_config(config)
        parallel = moe.moe_parallel_config
        if (
            parallel.all2all_backend != AUTO_BACKEND
            or not parallel.use_ep
            or not marker
        ):
            raise ValueError(
                "HcuCTW4A8AutoMoEMethod requires deepep_auto with EP and the "
                "HCU deepep_auto marker"
            )
        self._config = config
        self._backend = AUTO_BACKEND
        self._capacity = moe.max_num_tokens
        # Decode-side capacity: old 0.28.1 auto allocated LL with
        # max_num_seqs * (1 + num_speculative_tokens), not the prefill budget.
        self._ll_capacity = min(
            int(self._capacity), engine_auto_ll_capacity(config)
        )
        scheduler = config.scheduler_config
        spec = getattr(config, "speculative_config", None)
        capacity_key = (
            getattr(scheduler, "max_num_seqs", None),
            getattr(scheduler, "max_num_batched_tokens", None),
            getattr(spec, "num_speculative_tokens", None),
            self._ll_capacity,
            self._capacity,
        )
        if capacity_key not in _LOGGED_CAPACITIES:
            _LOGGED_CAPACITIES.add(capacity_key)
            logger.warning(
                "DeepEP auto CT capacity: max_num_seqs=%s "
                "max_num_batched_tokens=%s num_speculative_tokens=%s "
                "ll_capacity=%s ht_capacity=%s",
                getattr(scheduler, "max_num_seqs", None),
                getattr(scheduler, "max_num_batched_tokens", None),
                getattr(spec, "num_speculative_tokens", None),
                self._ll_capacity,
                self._capacity,
            )
        if self._ll_capacity <= 0:
            raise ValueError("DeepEP auto computed a non-positive LL capacity")
        hooks = deep_auto_hook_report()
        if (
            not hooks.get("qsa_phase")
            or not int(hooks.get("runner_dummy", 0))
            or not hooks.get("cudagraph_capture")
        ):
            raise RuntimeError(
                "Qwen4 DeepEP auto requires the QSA is_prefilling and "
                "GPUModelRunner._dummy_run phase hooks plus the CudaGraph "
                f"capture-mode hook; installed={hooks}"
            )
        self._packed = None
        self._failed = False
        self._ll_kernel = None
        self._ht_kernel = None
        self._ops = get_ops()
        # Build both delegate families; validate every provider used by HT or LL.
        validate_ops(self._ops, "deepep_low_latency", moe.swiglu_limit)
        validate_ops(self._ops, "deepep_high_throughput", moe.swiglu_limit)

    @property
    def topk_indices_dtype(self):
        # Both current Core DeepEP HT/LL prepare delegates require int64 IDs.
        return torch.int64

    def maybe_roundup_sizes(
        self,
        hidden_size,
        intermediate_size_per_partition,
        act_dtype,
        moe_parallel_config,
    ):
        if hidden_size % 512 or intermediate_size_per_partition % 256:
            raise ValueError(
                "HIPC requires H%512==0 and I%256==0; implicit padding is "
                "unsupported"
            )
        from ..moe.ct_w4a8_prepare import HcuCTLLPrepareAndFinalize

        if hidden_size not in HcuCTLLPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES:
            raise ValueError("HCU DeepEP LL does not support this hidden size")
        return hidden_size, intermediate_size_per_partition

    @property
    def supports_eplb(self):
        # Static deployment slots are validated by the existing method; dynamic
        # EPLB cannot move the two pre-built HIPC layouts safely.
        return False

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        if self._packed is not None:
            raise RuntimeError("CT W4A8 parameters already created")
        self._packed = PackedCTWeights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            extra_weight_attrs.get("weight_loader"),
        )
        extras = {
            k: v
            for k, v in extra_weight_attrs.items()
            if k not in ("weight_loader", "is_transposed", "quant_method")
        }
        from vllm.model_executor.utils import set_weight_attrs

        for parameter in layer.parameters(recurse=False):
            set_weight_attrs(parameter, extras)

    def get_fused_moe_quant_config(self, layer):
        if self.moe_quant_config is not None:
            return self.moe_quant_config
        if self._packed is None or self._packed.scales is None:
            return None
        return FusedMoEQuantConfig.make(
            torch.int8,
            per_act_token_quant=True,
            per_out_ch_quant=False,
            block_shape=None,
            weight_dtype="int4",
            w1_scale=self._packed.scales[0],
            w2_scale=self._packed.scales[1],
            gemm1_clamp_limit=self.moe.swiglu_limit,
        )

    def _plan_parallel(self) -> tuple[object, object]:
        """Return (ll_moe, ht_moe) shallow copies with fixed delegate backend."""

        ll_moe = copy.copy(self.moe)
        ht_moe = copy.copy(self.moe)
        ll_moe.moe_parallel_config = copy.copy(self.moe.moe_parallel_config)
        ht_moe.moe_parallel_config = copy.copy(self.moe.moe_parallel_config)
        ll_moe.moe_parallel_config.all2all_backend = "deepep_low_latency"
        ht_moe.moe_parallel_config.all2all_backend = "deepep_high_throughput"
        ll_moe.max_num_tokens = self._ll_capacity
        return ll_moe, ht_moe

    def process_weights_after_loading(self, layer):
        from .ct_w4a8 import validate_topology
        import vllm.model_executor.layers.fused_moe.modular_kernel as mk

        if self._packed is None or self._failed:
            raise RuntimeError(
                "CT W4A8 auto is uninitialized or failed; restart worker"
            )
        validate_topology(self._config, self.moe)
        validate_auto_graph_mode(self._config)
        if self._ll_capacity != min(
            int(self._capacity),
            engine_auto_ll_capacity(self._config),
        ):
            raise RuntimeError(
                "CT W4A8 auto LL capacity changed after construction"
            )
        if (
            self._backend != self.moe.moe_parallel_config.all2all_backend
            or self._capacity != self.moe.max_num_tokens
        ):
            raise RuntimeError(
                "CT W4A8 auto backend/capacity changed after construction"
            )
        if self._ll_kernel is not None and self._ht_kernel is not None:
            return
        if self._packed.state == "ready":
            raise RuntimeError(
                "CT W4A8 auto weights are packed but the dual kernels are "
                "missing; restart worker"
            )
        ll_moe, ht_moe = self._plan_parallel()
        routing_tables = layer._expert_routing_tables()
        descriptor = FusedMoEQuantConfig.make(
            torch.int8,
            per_act_token_quant=True,
            weight_dtype="int4",
        )
        try:
            ll_prepare = make_prepare(
                ll_moe,
                descriptor,
                routing_tables,
                config=self._config,
            )
            ht_prepare = make_prepare(
                ht_moe,
                descriptor,
                routing_tables,
                config=self._config,
            )
            from vllm.model_executor.layers.fused_moe.all2all_utils import (
                get_ep_all2all_manager,
            )

            manager = get_ep_all2all_manager()
            if not getattr(manager, "is_deepep_auto_manager", False):
                raise RuntimeError(
                    "DeepEP auto requires the HCU DeepEPAutoAll2AllManager"
                )
            ll_buffer = getattr(ll_prepare, "buffer", None)
            ht_buffer = getattr(ht_prepare, "buffer", None)
            if ll_buffer is None or ht_buffer is None or ll_buffer is not ht_buffer:
                raise RuntimeError(
                    "DeepEP auto HT/LL prepares must share the same buffered "
                    "handle from DeepEPAutoAll2AllManager"
                )
            if getattr(manager, "_auto_handle", None) is not ll_buffer:
                raise RuntimeError(
                    "DeepEP auto manager handle is not the LL prepare buffer"
                )
            if getattr(ll_buffer, "low_latency_mode", None) is not True:
                raise RuntimeError(
                    "DeepEP auto expects the shared manager buffer to be "
                    "allocated in low-latency mode"
                )
            buffer_rank = getattr(ll_buffer, "rank", None)
            if buffer_rank is None:
                raise RuntimeError("DeepEP auto shared buffer has no rank")
            if int(buffer_rank) != int(ht_moe.moe_parallel_config.ep_rank):
                raise RuntimeError(
                    "DeepEP auto shared buffer rank disagrees with ep_rank: "
                    f"{buffer_rank} vs {ht_moe.moe_parallel_config.ep_rank}"
                )
            buffer_group = getattr(ll_buffer, "group", None)
            if buffer_group is not None:
                try:
                    group_size = (
                        buffer_group.size()
                        if callable(getattr(buffer_group, "size", None))
                        else getattr(buffer_group, "size", None)
                    )
                except Exception:
                    group_size = None
                if group_size is not None and int(group_size) != int(
                    ht_moe.moe_parallel_config.ep_size
                ):
                    raise RuntimeError(
                        "DeepEP auto shared buffer group size disagrees with "
                        f"EP size: {group_size} vs "
                        f"{ht_moe.moe_parallel_config.ep_size}"
                    )
            if getattr(ll_prepare, "reset_before_dispatch", False):
                raise RuntimeError(
                    "DeepEP auto LL prepare has per-layer "
                    "reset_before_dispatch; per-forward cleanup contract is "
                    "ambiguous"
                )
            if (
                getattr(ht_prepare, "rank_expert_offset", None)
                != int(ht_moe.moe_parallel_config.ep_rank)
                * int(ht_moe.num_local_experts)
            ):
                raise RuntimeError(
                    "DeepEP auto HT rank_expert_offset does not match "
                    "ep_rank * num_local_experts"
                )
            if (
                int(ll_prepare.num_dispatchers())
                != int(ht_prepare.num_dispatchers())
                or int(ll_prepare.num_dispatchers())
                != int(ht_moe.moe_parallel_config.ep_size)
            ):
                raise RuntimeError(
                    "DeepEP auto LL/HT dispatcher count disagrees with EP size"
                )
            expert_map = getattr(layer, "expert_map", None)
            if expert_map is None or tuple(expert_map.shape) != (
                int(self.moe.num_experts),
            ):
                raise RuntimeError(
                    "DeepEP auto requires the canonical per-expert expert_map"
                )
            ep_rank = int(ht_moe.moe_parallel_config.ep_rank)
            num_local = int(self.moe.num_local_experts)
            expected = [
                g % num_local if g // num_local == ep_rank else -1
                for g in range(int(self.moe.num_experts))
            ]
            if expert_map.tolist() != expected:
                raise RuntimeError(
                    "DeepEP auto expert_map is not the canonical "
                    "contiguous linear ownership map for this EP rank"
                )
            for delegate in (ll_prepare, ht_prepare):
                dtype = delegate.topk_indices_dtype()
                if dtype != torch.int64:
                    raise RuntimeError(
                        "DeepEP auto expects int64 top-k IDs, got "
                        f"{dtype!r} from {type(delegate).__name__}"
                    )
            # Shared-buffer HT->LL hygiene: the LL adapter cleans once per
            # ForwardContext (captured into the FULL replay graph), mirroring
            # old vllm_hcu auto.
            ll_prepare._auto_clean_low_latency_buffer = True
            # Pack once with the N32 view (LL masked path).  The HT contiguous
            # path consumes the original packed INT8 storage from the layer
            # parameters, which aliases the same bytes.
            self._packed.pack(self._ops.pack, self._ops.view_n32)
            self.moe_quant_config = self.get_fused_moe_quant_config(layer)
            raw_weights = (
                layer.w13_weight_packed,
                layer.w2_weight_packed,
            )
            ll_experts = make_experts(
                ll_moe,
                self.moe_quant_config,
                self._packed.weights,
                self._ops,
                ll_prepare,
            )
            ht_experts = make_experts(
                ht_moe,
                self.moe_quant_config,
                raw_weights,
                self._ops,
                ht_prepare,
            )
            from ..hy4_expert_gather import configure

            configure(ll_experts, self._config, ll_moe, ll_prepare)
            configure(ht_experts, self._config, ht_moe, ht_prepare)
            self._ll_kernel = mk.FusedMoEKernel(ll_prepare, ll_experts)
            self._ht_kernel = mk.FusedMoEKernel(ht_prepare, ht_experts)
            if not (
                self._ll_kernel.output_is_reduced()
                and self._ht_kernel.output_is_reduced()
            ):
                raise RuntimeError(
                    "DeepEP auto HT/LL kernels must both report reduced output"
                )
            # Keep the historical attribute present for generic inspection;
            # apply() selects the live per-forward kernel explicitly.
            self.moe_kernel = self._ll_kernel
        except BaseException:
            self._failed = True
            raise

    def apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts,
        shared_experts_input,
    ):
        if (
            self._failed
            or self._ll_kernel is None
            or self._ht_kernel is None
            or self._packed.state != "ready"
        ):
            raise RuntimeError("CT W4A8 auto weights/kernel are not ready")
        use_low_latency = choose_deepep_auto_low_latency(
            self._config,
            num_tokens=x.shape[0],
            ll_capacity=self._ll_capacity,
            ht_capacity=self._capacity,
        )
        if x.shape[0] > self._capacity and not use_low_latency:
            # Group-consistent capacity rejection normally fires inside
            # choose(); keep a single-rank guard only after the collective.
            raise ValueError("CT W4A8 auto input exceeds checked token capacity")
        if use_low_latency and x.shape[0] > self._ll_capacity:
            # For FULL graph the synced bucket is identical on every rank;
            # for NONE, _dp_phase_sync falls back all ranks to HT before here.
            raise RuntimeError(
                "CT W4A8 auto decode batch exceeds checked LL capacity "
                f"({x.shape[0]} > {self._ll_capacity})"
            )
        if topk_ids.dtype != torch.int64:
            topk_ids = topk_ids.to(torch.int64)
        kernel = self._ll_kernel if use_low_latency else self._ht_kernel
        return kernel.apply(
            hidden_states=x,
            w1=layer.w13_weight_packed,
            w2=layer.w2_weight_packed,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )
