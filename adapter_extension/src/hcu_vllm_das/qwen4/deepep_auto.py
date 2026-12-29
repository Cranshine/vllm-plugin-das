# SPDX-License-Identifier: Apache-2.0
"""DeepEP auto backend for the Qwen4 plugin.

The DeepEP library only exposes the HT (high-throughput) and LL (low-latency)
dispatch/combine interfaces.  The policy lives here:

* prefill / mixed / IFB prefill -> HT (+ contiguous experts)
* pure decode                   -> LL (+ masked experts)

The plugin selects the delegate before each MoE call.  For DP>1 the phase
evidence is reduced across the DP group so every EP participant enters the
same DeepEP collective.  Full decode graphs keep LL; uncaptured prefill/mixed
work uses eager HT (the graph policy normalizes dynamic auto to
FULL_DECODE_ONLY).
"""

from __future__ import annotations

import functools
import logging
import os
import threading
from typing import Any

logger = logging.getLogger(__name__)

AUTO_BACKEND = "deepep_auto"
UPSTREAM_BACKEND = "deepep_low_latency"
_MARKER_ENV = "VLLM_HCU_DEEPEP_AUTO"
_MARKER_KEY = "deepep_auto"

_install_lock = threading.Lock()
_installed = False
_auto_manager_cls = None

# Old vllm_hcu framework constants (0.28.1 reference).
_HT_NVL_BUFFER_BYTES = 1_000_000_000
_HT_RDMA_BUFFER_BYTES = 500_000_000


# ---------------------------------------------------------------------------
# config marker helpers
# ---------------------------------------------------------------------------


def marker_from_config(vllm_config: object | None) -> bool:
    """Return True when the sidecar/config marker selected DeepEP auto."""

    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
        except Exception:
            vllm_config = None
    if vllm_config is not None:
        additional = getattr(vllm_config, "additional_config", None)
        if isinstance(additional, dict):
            hcu = additional.get("hcu")
            if isinstance(hcu, dict) and hcu.get(_MARKER_KEY) is True:
                return True
            if additional.get(_MARKER_KEY) is True:
                return True
    return os.environ.get(_MARKER_ENV) == "1"


def auto_requested(vllm_config: object | None = None) -> bool:
    return marker_from_config(vllm_config)


def _mark_args(args: object) -> None:
    additional = getattr(args, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        try:
            setattr(args, "additional_config", additional)
        except Exception:
            pass
    hcu = additional.get("hcu")
    if not isinstance(hcu, dict):
        hcu = {}
        additional["hcu"] = hcu
    hcu[_MARKER_KEY] = True
    # The engine core/worker is a child process; the environment marker keeps
    # the sidecar alive even if an intermediate config drops additional_config.
    os.environ[_MARKER_ENV] = "1"


def _normalize_graph_policy(args: object) -> None:
    """Narrow dynamic auto graphs to FULL_DECODE_ONLY (HT is eager)."""

    try:
        dp_size = int(getattr(args, "data_parallel_size", 1) or 1)
        if dp_size <= 1:
            return
        compilation = getattr(args, "compilation_config", None)
        if compilation is None:
            return
        from vllm.config.compilation import CUDAGraphMode

        mode = getattr(compilation, "cudagraph_mode", None)
        if isinstance(mode, str):
            mode = CUDAGraphMode[mode]
        if mode in (CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL):
            compilation.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        elif mode == CUDAGraphMode.PIECEWISE:
            compilation.cudagraph_mode = CUDAGraphMode.NONE
    except Exception as exc:  # pragma: no cover - defensive at engine-args boundary
        logger.warning("DeepEP auto graph policy normalization skipped: %s", exc)


def _normalize_engine_args(args: object) -> bool:
    """Map CLI-facing deepep_auto to upstream LL + HCU sidecar marker."""

    if getattr(args, "all2all_backend", None) != AUTO_BACKEND:
        return False
    try:
        setattr(args, "all2all_backend", UPSTREAM_BACKEND)
    except Exception:
        return False
    _mark_args(args)
    _normalize_graph_policy(args)
    return True


# ---------------------------------------------------------------------------
# DeepEP auto all2all manager (one shared buffer for HT and LL)
# ---------------------------------------------------------------------------


def _auto_manager():
    """Build the HCU-owned manager class (lazy import for CPU-only tools)."""

    global _auto_manager_cls
    if _auto_manager_cls is not None:
        return _auto_manager_cls
    from vllm import envs
    from vllm.distributed.device_communicators.all2all import (
        DeepEPLLAll2AllManager,
    )

    class DeepEPAutoAll2AllManager(DeepEPLLAll2AllManager):
        """One DeepEP buffer serves both HT and LL delegates.

        Mirrors vllm_hcu 0.28.1 ``install_deep_ep_auto_manager``: the LL
        manager's buffer is allocated in low-latency mode with the union of
        HT/LL NVL/RDMA budgets and QP counts.
        """

        is_deepep_auto_manager = True

        def __init__(self, cpu_group, tcp_store_group=None):
            super().__init__(cpu_group, tcp_store_group)
            self.num_sms = 48
            try:
                self.set_num_sms(self.num_sms)
            except Exception:
                logger.warning("DeepEP auto could not set num_sms", exc_info=True)

        def set_num_sms(self, num_sms: int) -> None:
            import deep_ep

            deep_ep.Buffer.set_num_sms(min(int(num_sms), int(self.num_sms)))

        def max_sms_used(self) -> int | None:
            return self.num_sms

        def get_handle(self, kwargs):
            """Size one buffer from the LL call; reuse it for the HT call.

            vLLM's upstream HT path calls ``get_handle({})`` (the HT manager
            has no sizing arguments).  The auto manager is constructed from
            the LL manager and therefore needs the LL sizing call first.
            """

            if kwargs:
                handle = super().get_handle(kwargs)
                self._auto_handle = handle
                return handle
            handle = getattr(self, "_auto_handle", None)
            if handle is None:
                raise RuntimeError(
                    "DeepEP auto HT handle requested before the LL sizing "
                    "call populated the shared buffer"
                )
            return handle

        def _make_all2all_kwargs(
            self,
            max_num_tokens_per_dp_rank: int,
            token_hidden_size: int,
            num_ep_ranks: int,
            num_global_experts: int,
            num_local_experts: int,
        ) -> dict[str, Any]:
            import deep_ep

            internode = bool(getattr(self, "internode", False))
            force_intra = bool(
                envs.VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE
            )
            ht_rdma_bytes = (
                _HT_RDMA_BUFFER_BYTES
                if internode and not force_intra
                else 0
            )
            ht_qps_per_rank = 30 if ht_rdma_bytes else 1
            ll_nvl_bytes = envs.VLLM_DEEPEP_BUFFER_SIZE_MB * 1024 * 1024
            ll_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(
                num_max_dispatch_tokens_per_rank=max_num_tokens_per_dp_rank,
                hidden=token_hidden_size,
                num_ranks=num_ep_ranks,
                num_experts=num_global_experts,
            )
            if ll_rdma_bytes is None:
                raise RuntimeError("DeepEP LL failed to size its RDMA buffer")
            return {
                "group": self.cpu_group,
                "num_nvl_bytes": max(_HT_NVL_BUFFER_BYTES, ll_nvl_bytes),
                "num_rdma_bytes": max(ht_rdma_bytes, int(ll_rdma_bytes)),
                "low_latency_mode": True,
                "num_qps_per_rank": max(ht_qps_per_rank, num_local_experts),
                "allow_nvlink_for_low_latency_mode": True,
                "allow_mnnvl": envs.VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL,
                "explicitly_destroy": True,
                "enable_shrink": bool(
                    getattr(self, "support_fault_tolerance", False)
                ),
            }

    _auto_manager_cls = DeepEPAutoAll2AllManager
    return _auto_manager_cls


def new_auto_manager(cpu_group, tcp_store_group=None):
    return _auto_manager()(cpu_group, tcp_store_group)


# ---------------------------------------------------------------------------
# phase selection
# ---------------------------------------------------------------------------


def _iter_attention_metadata(value: object, seen: set[int]):
    if value is None:
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from _iter_attention_metadata(item, seen)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_attention_metadata(item, seen)
        return
    identity = id(value)
    if identity in seen:
        return
    seen.add(identity)
    yield value


def _attention_phase(attn_metadata: object) -> tuple[bool, bool, bool]:
    """Return (found, has_prefill, is_pure_decode) from attention metadata."""

    found = False
    has_prefill = False
    has_decode = False
    for meta in _iter_attention_metadata(attn_metadata, set()):
        num_prefills = getattr(meta, "num_prefills", None)
        if num_prefills is None:
            continue
        found = True
        try:
            if int(num_prefills) > 0:
                has_prefill = True
        except (TypeError, ValueError):
            has_prefill = True
        num_decodes = getattr(meta, "num_decodes", None)
        num_spec_decodes = getattr(meta, "num_spec_decodes", None)
        for value in (num_decodes, num_spec_decodes):
            if value is not None:
                try:
                    if int(value) > 0:
                        has_decode = True
                except (TypeError, ValueError):
                    pass
    return found, has_prefill, bool(found and not has_prefill and has_decode)


def _local_phase(ctx: object) -> tuple[bool, bool]:
    """Return (active, pure_decode) local evidence."""

    attn = getattr(ctx, "attn_metadata", None)
    found, has_prefill, pure_decode = _attention_phase(attn)
    if found:
        active = has_prefill or pure_decode
        return active, pure_decode
    descriptor = getattr(ctx, "batch_descriptor", None)
    num_tokens = getattr(descriptor, "num_tokens", None)
    if num_tokens is not None:
        try:
            return int(num_tokens) > 0, False
        except (TypeError, ValueError):
            pass
    return False, False


def _dp_phase_sync(
    vllm_config: object,
    local_active: bool,
    local_decode: bool,
) -> bool:
    """HT unless every active DP rank reports pure decode (old auto contract)."""

    try:
        parallel = getattr(vllm_config, "parallel_config", None)
        dp_size = int(getattr(parallel, "data_parallel_size", 1) or 1)
    except Exception:
        dp_size = 1
    if dp_size <= 1:
        return bool(local_active and local_decode)
    try:
        import torch
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_dp_group

        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            # Capture must not issue a collective; the caller uses the graph
            # mode / attention metadata contract for capture forwards.
            return bool(local_active and local_decode)
        dp_group = get_dp_group()
        device = dp_group.device
        process_group = dp_group.device_group
        if bool(
            getattr(parallel, "disable_nccl_for_dp_synchronization", False)
        ):
            device = "cpu"
            process_group = dp_group.cpu_group
        evidence = torch.tensor(
            [int(local_active), int(local_active and local_decode)],
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(evidence, group=process_group)
        active_ranks, decode_ranks = (
            int(v) for v in evidence.cpu().tolist()
        )
        return active_ranks > 0 and decode_ranks == active_ranks
    except Exception:
        logger.warning(
            "DeepEP auto DP phase synchronization unavailable; "
            "falling back to local phase evidence",
            exc_info=True,
        )
        return bool(local_active and local_decode)


def choose_deepep_auto_low_latency(vllm_config: object | None = None) -> bool:
    """Select the per-forward DeepEP delegate.

    True means LL/masked experts; False means HT/contiguous experts.
    The result is cached on the ForwardContext so all MoE layers of one
    forward observe the same mode (and only one DP phase reduction runs).
    """

    try:
        from vllm.forward_context import get_forward_context

        ctx = get_forward_context()
    except Exception:
        return False
    if ctx is None:
        return False
    cached = getattr(ctx, "_hcu_deepep_auto_low_latency", None)
    if cached is not None:
        return bool(cached)
    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
        except Exception:
            vllm_config = None
    mode = getattr(ctx, "cudagraph_runtime_mode", None)
    mode_name = getattr(mode, "name", str(mode))
    if mode_name in ("FULL", "FULL_DECODE_ONLY"):
        result = True
    elif mode_name == "PIECEWISE":
        result = False
    else:
        local_active, local_decode = _local_phase(ctx)
        result = _dp_phase_sync(vllm_config, local_active, local_decode)
    try:
        setattr(ctx, "_hcu_deepep_auto_low_latency", bool(result))
        setattr(ctx, "deepep_auto_use_low_latency", bool(result))
    except Exception:
        pass
    logger.debug(
        "DeepEP auto delegate=%s mode=%s",
        "LL" if result else "HT",
        mode_name,
    )
    return bool(result)


# ---------------------------------------------------------------------------
# installation of engine-args / config / communicator hooks
# ---------------------------------------------------------------------------


def _patch_engine_args() -> None:
    from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs

    original_post_init = EngineArgs.__post_init__
    if not getattr(original_post_init, "_hcu_deepep_auto_patched", False):

        @functools.wraps(original_post_init)
        def post_init(self):
            original_post_init(self)
            _normalize_engine_args(self)

        post_init._hcu_deepep_auto_patched = True  # type: ignore[attr-defined]
        EngineArgs.__post_init__ = post_init

    for cls in (EngineArgs, AsyncEngineArgs):
        original_add = cls.__dict__.get("add_cli_args")
        if original_add is None or isinstance(original_add, staticmethod):
            original_add = getattr(cls, "add_cli_args")
        if getattr(original_add, "_hcu_deepep_auto_choices", False):
            continue

        @functools.wraps(original_add)
        def add_cli_args(parser, _original=original_add):
            result = _original(parser)
            target = result if result is not None else parser
            actions = {
                getattr(action, "dest", None): action
                for action in getattr(target, "_actions", ())
            }
            action = actions.get("all2all_backend")
            if action is not None:
                choices = getattr(action, "choices", None)
                if choices is not None and AUTO_BACKEND not in choices:
                    action.choices = tuple(choices) + (AUTO_BACKEND,)
            return result

        add_cli_args._hcu_deepep_auto_choices = True  # type: ignore[attr-defined]
        setattr(cls, "add_cli_args", staticmethod(add_cli_args))

    original_create = EngineArgs.create_engine_config
    if not getattr(original_create, "_hcu_deepep_auto_patched", False):

        @functools.wraps(original_create)
        def create_engine_config(self, *args, **kwargs):
            # Covers EngineArgs instances created before the plugin was
            # activated (e.g. the first CLI construction that triggered
            # general-plugin discovery inside EngineArgs.__post_init__).
            _normalize_engine_args(self)
            return original_create(self, *args, **kwargs)

        create_engine_config._hcu_deepep_auto_patched = True  # type: ignore[attr-defined]
        EngineArgs.create_engine_config = create_engine_config


def _patch_moe_parallel_config() -> None:
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
    )

    original_make = FusedMoEParallelConfig.make
    if not getattr(original_make, "_hcu_deepep_auto_patched", False):

        @functools.wraps(original_make)
        def make(*args, **kwargs):
            result = original_make(*args, **kwargs)
            if result.use_ep and marker_from_config(None):
                result.all2all_backend = AUTO_BACKEND
            return result

        make._hcu_deepep_auto_patched = True  # type: ignore[attr-defined]
        FusedMoEParallelConfig.make = staticmethod(make)

    if not hasattr(FusedMoEParallelConfig, "use_deepep_auto_kernels"):
        FusedMoEParallelConfig.use_deepep_auto_kernels = property(
            lambda self: bool(
                self.use_all2all_kernels
                and self.all2all_backend == AUTO_BACKEND
            )
        )
    if not hasattr(FusedMoEConfig, "use_deepep_auto_kernels"):
        FusedMoEConfig.use_deepep_auto_kernels = property(
            lambda self: self.moe_parallel_config.use_deepep_auto_kernels
        )
    # Mirrors vllm_hcu 0.28.1 config_runtime.use_batched_activation_format /
    # needs_round_robin_routing_tables: auto owns both layouts, and the LL
    # delegate needs the round-robin routing tables built up front.
    for name in (
        "use_batched_activation_format",
        "needs_round_robin_routing_tables",
    ):
        prop = getattr(FusedMoEParallelConfig, name)
        if getattr(prop.fget, "_hcu_deepep_auto_wrapped", False):
            continue
        original_fget = prop.fget

        def fget(self, _original=original_fget):
            return bool(self.use_deepep_auto_kernels or _original(self))

        fget._hcu_deepep_auto_wrapped = True  # type: ignore[attr-defined]
        setattr(FusedMoEParallelConfig, name, property(fget))


def _patch_communicator() -> None:
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )

    original_init = CudaCommunicator.__init__
    if getattr(original_init, "_hcu_deepep_auto_patched", False):
        return

    @functools.wraps(original_init)
    def init(
        self,
        cpu_group,
        device=None,
        device_group=None,
        unique_name="",
        global_ranks=None,
        global_world_size=None,
        tcp_store_group=None,
        use_all2all=False,
    ):
        original_init(
            self,
            cpu_group,
            device=device,
            device_group=device_group,
            unique_name=unique_name,
            global_ranks=global_ranks,
            global_world_size=global_world_size,
            tcp_store_group=tcp_store_group,
            use_all2all=use_all2all,
        )
        if not marker_from_config(None):
            return
        if not getattr(self, "use_all2all", False):
            return
        if getattr(self, "all2all_manager", None) is None:
            return
        self.all2all_manager = new_auto_manager(
            self.cpu_group, tcp_store_group
        )

    init._hcu_deepep_auto_patched = True  # type: ignore[attr-defined]
    CudaCommunicator.__init__ = init


def install_deepep_auto() -> None:
    """Install all hooks once during Qwen4 extension activation."""

    global _installed
    with _install_lock:
        if _installed:
            return
        _patch_engine_args()
        _patch_moe_parallel_config()
        _patch_communicator()
        _installed = True


__all__ = [
    "AUTO_BACKEND",
    "UPSTREAM_BACKEND",
    "auto_requested",
    "choose_deepep_auto_low_latency",
    "install_deepep_auto",
    "marker_from_config",
    "new_auto_manager",
]
