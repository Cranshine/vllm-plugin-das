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
import inspect
import logging
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

logger = logging.getLogger(__name__)

AUTO_BACKEND = "deepep_auto"
UPSTREAM_BACKEND = "deepep_low_latency"
_MARKER_ENV = "VLLM_HCU_DEEPEP_AUTO"
_MARKER_KEY = "deepep_auto"

_install_lock = threading.Lock()
_installed = False
_auto_manager_cls = None
_DUMMY_PHASE: ContextVar[str | None] = ContextVar(
    "hcu_deepep_auto_dummy_phase", default=None
)
_CAPTURE_MODE: ContextVar[object | None] = ContextVar(
    "hcu_deepep_auto_capture_mode", default=None
)


def _trace_log(message: str, *args: object) -> None:
    """Opt-in smoke tracing (logger level is reset by vLLM logging config)."""

    if os.environ.get("VLLM_HCU_DEEPEP_AUTO_TRACE", "0") == "1":
        logger.warning(message, *args)


_TRACE_CLEAN_COUNTER = None
_TRACE_HT_SEEN: set[tuple[int, int, int]] = set()


def trace_clean_hit(device: object = None) -> None:
    """Device-side counter incremented by the LL cleanup block.

    Called inside the cleanup block so ``add_`` is captured into FULL graphs
    and replayed with the real cleanup.  The execute_model trace wrapper reads
    the counter delta after each step.
    """

    if os.environ.get("VLLM_HCU_DEEPEP_AUTO_TRACE", "0") != "1":
        return
    import torch

    global _TRACE_CLEAN_COUNTER
    if _TRACE_CLEAN_COUNTER is None:
        _TRACE_CLEAN_COUNTER = torch.zeros(
            1, dtype=torch.int64, device=device
        )
    _TRACE_CLEAN_COUNTER.add_(1)


def _trace_clean_total() -> int:
    if _TRACE_CLEAN_COUNTER is None:
        return 0
    try:
        return int(_TRACE_CLEAN_COUNTER.item())
    except Exception:
        return -1


def trace_ht_receive(
    sender_rows: int, recv_rows: int, topk: int
) -> None:
    """Deduplicated HT send/receive row evidence for memory budgeting."""

    if os.environ.get("VLLM_HCU_DEEPEP_AUTO_TRACE", "0") != "1":
        return
    key = (int(sender_rows), int(recv_rows), int(topk))
    if key in _TRACE_HT_SEEN:
        return
    _TRACE_HT_SEEN.add(key)
    _trace_log(
        "DeepEP auto HT rows: sender_rows=%d recv_rows=%d topk=%d",
        sender_rows,
        recv_rows,
        topk,
    )
_HOOK_REPORT: dict[str, object] = {
    "qsa_phase": False,
    "runner_dummy": 0,
    "qsa_build_hits": 0,
    "qsa_update_hits": 0,
    "runner_dummy_hits": 0,
    "cudagraph_capture": False,
}


@contextmanager
def _deepep_auto_capture_mode_scope(cudagraph_mode: object | None):
    """Expose the descriptor mode while upstream calls FULL capture as NONE."""

    token = _CAPTURE_MODE.set(cudagraph_mode)
    try:
        yield
    finally:
        _CAPTURE_MODE.reset(token)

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
            # Explicit per-engine config (including an explicit empty dict)
            # wins over a stale environment marker.
            return False
        # A worker-serialized config may omit additional_config entirely; keep
        # the child-process env marker as the fallback only for that case.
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


def _auto_ll_capacity(args: object) -> int | None:
    """Decode-side LL capacity (old 0.28.1 auto bound)."""

    max_num_seqs = getattr(args, "max_num_seqs", None)
    if max_num_seqs is None:
        return None
    try:
        max_num_seqs_int = int(max_num_seqs)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"DeepEP auto has invalid max_num_seqs={max_num_seqs!r}"
        ) from exc
    if max_num_seqs_int <= 0:
        raise ValueError(
            f"DeepEP auto requires positive max_num_seqs, got {max_num_seqs!r}"
        )
    spec = getattr(args, "speculative_config", None)
    num_spec = 0
    if isinstance(spec, dict):
        num_spec = spec.get("num_speculative_tokens", 0) or 0
    elif spec is not None:
        num_spec = getattr(spec, "num_speculative_tokens", 0) or 0
    capacity = max_num_seqs_int * (1 + int(num_spec))
    max_batched = getattr(args, "max_num_batched_tokens", None)
    if max_batched is not None:
        max_batched_int = int(max_batched)
        if max_batched_int <= 0:
            raise ValueError(
                "DeepEP auto requires positive max_num_batched_tokens, got "
                f"{max_batched!r}"
            )
        capacity = min(capacity, max_batched_int)
    return max(1, capacity)


def auto_ll_capacity_from_config(vllm_config: object) -> int:
    """Decode-side LL capacity from the final scheduler/spec config."""

    scheduler = getattr(vllm_config, "scheduler_config", None)
    spec = getattr(vllm_config, "speculative_config", None)
    raw_max_num_seqs = getattr(scheduler, "max_num_seqs", None)
    raw_max_batched = getattr(scheduler, "max_num_batched_tokens", None)
    try:
        max_num_seqs = int(raw_max_num_seqs)
        max_batched = int(raw_max_batched)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "DeepEP auto final config is missing scheduler capacity bounds: "
            f"max_num_seqs={raw_max_num_seqs!r}, "
            f"max_num_batched_tokens={raw_max_batched!r}"
        ) from exc
    if max_num_seqs <= 0 or max_batched <= 0:
        raise ValueError(
            "DeepEP auto requires positive scheduler capacity bounds: "
            f"max_num_seqs={max_num_seqs}, max_num_batched_tokens={max_batched}"
        )
    num_spec = int(getattr(spec, "num_speculative_tokens", 0) or 0)
    capacity = max(1, max_num_seqs * (1 + num_spec))
    capacity = min(capacity, max_batched)
    return max(1, capacity)


def engine_auto_ll_capacity(vllm_config: object) -> int:
    """Engine-level LL capacity (target policy, shared by MTP/draft layers).

    MTP/draft sub-configs may temporarily set ``num_speculative_tokens=1``
    while sharing the target's capture buckets; they must not shrink the
    engine-wide LL capacity below the capture grid.
    """

    additional = getattr(vllm_config, "additional_config", None)
    if isinstance(additional, dict):
        hcu = additional.get("hcu")
        if isinstance(hcu, dict):
            stored = hcu.get("deepep_auto_ll_capacity")
            if stored is not None:
                try:
                    capacity = int(stored)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "DeepEP auto sidecar deepep_auto_ll_capacity is "
                        f"invalid: {stored!r}"
                    ) from exc
                if capacity <= 0:
                    raise ValueError(
                        "DeepEP auto sidecar deepep_auto_ll_capacity must be "
                        f"positive, got {capacity}"
                    )
                return capacity
    return auto_ll_capacity_from_config(vllm_config)


def _normalize_final_compilation(vllm_config: object) -> None:
    """Normalize the FINAL VllmConfig graph policy after vLLM defaults merge.

    EngineArgs early normalization cannot see vLLM's O2 default mode
    (FULL_AND_PIECEWISE) nor the independent --cudagraph-capture-sizes /
    --max-cudagraph-capture-size CLI fields, which are merged only inside
    create_engine_config.  Final None is never treated as permission to
    enable graphs; explicit NONE / eager stays NONE.
    """

    compilation = getattr(vllm_config, "compilation_config", None)
    if compilation is None:
        return
    from vllm.config.compilation import CUDAGraphMode

    mode = getattr(compilation, "cudagraph_mode", None)
    if isinstance(mode, str):
        mode = CUDAGraphMode[mode]
    if mode in (CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL):
        mode = CUDAGraphMode.FULL_DECODE_ONLY
    elif mode in (CUDAGraphMode.PIECEWISE, None):
        mode = CUDAGraphMode.NONE
    compilation.cudagraph_mode = mode
    if mode != CUDAGraphMode.FULL_DECODE_ONLY:
        return
    ll_capacity = engine_auto_ll_capacity(vllm_config)
    sizes = list(getattr(compilation, "cudagraph_capture_sizes", None) or ())
    if not sizes:
        raise ValueError(
            "DeepEP auto FULL_DECODE_ONLY requires non-empty "
            "cudagraph_capture_sizes; refusing to enable FULL graphs "
            "without buckets"
        )
    filtered = [int(size) for size in sizes if int(size) <= ll_capacity]
    if not filtered:
        raise ValueError(
            "DeepEP auto: all cudagraph_capture_sizes "
            f"{sizes!r} exceed the decode-side LL capacity {ll_capacity}; "
            "refusing to keep oversized FULL buckets"
        )
    compilation.cudagraph_capture_sizes = filtered
    # Keep the derived max in lockstep with the filtered bucket list.
    compilation.max_cudagraph_capture_size = max(filtered)


def _normalize_engine_args(args: object) -> bool:
    """Map CLI-facing deepep_auto to upstream LL + HCU sidecar marker."""

    normalized = False
    if getattr(args, "all2all_backend", None) == AUTO_BACKEND:
        try:
            setattr(args, "all2all_backend", UPSTREAM_BACKEND)
        except Exception:
            return False
        _mark_args(args)
        normalized = True
    # Re-apply graph policy from the per-engine marker on later
    # create_engine_config calls even though backend is already LL by then.
    additional = getattr(args, "additional_config", None)
    marked = isinstance(additional, dict) and (
        additional.get(_MARKER_KEY) is True
        or (
            isinstance(additional.get("hcu"), dict)
            and additional["hcu"].get(_MARKER_KEY) is True
        )
    )
    if marked:
        ll_capacity = _auto_ll_capacity(args)
        additional = getattr(args, "additional_config", None)
        if ll_capacity and isinstance(additional, dict):
            hcu = additional.get("hcu")
            if not isinstance(hcu, dict):
                hcu = {}
                additional["hcu"] = hcu
            hcu["deepep_auto_ll_capacity"] = int(ll_capacity)
        normalized = True
    return normalized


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
            try:
                ll_rdma_bytes = int(ll_rdma_bytes)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "DeepEP LL returned an invalid RDMA buffer size hint"
                ) from exc
            if ll_rdma_bytes <= 0:
                raise RuntimeError(
                    "DeepEP LL failed to size a positive RDMA buffer"
                )
            result = {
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
            _trace_log(
                "DeepEP auto buffer rank=%s nvl=%.2fGiB rdma=%.2fGiB "
                "qps=%s max_tokens_per_dp_rank=%s",
                getattr(self, "rank", None),
                result["num_nvl_bytes"] / float(1 << 30),
                result["num_rdma_bytes"] / float(1 << 30),
                result["num_qps_per_rank"],
                max_num_tokens_per_dp_rank,
            )
            return result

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
    has_unknown_active = False
    for meta in _iter_attention_metadata(attn_metadata, set()):
        try:
            meta_active = int(getattr(meta, "num_actual_tokens", 0) or 0) > 0
        except (TypeError, ValueError):
            # Unreadable token counts are unknown, never positive decode
            # evidence.
            meta_active = None
        recognized = False
        meta_unknown = False
        # vLLM 0.33 CommonAttentionMetadata carries an explicit per-request
        # is_prefilling bool tensor.  Qwen4 QSA metadata drops it, so the
        # Qwen4 activation patch attaches it back to the built metadata; GDN
        # metadata also carries num_prefills/num_decodes.
        is_prefilling = getattr(meta, "is_prefilling", None)
        if is_prefilling is not None:
            found = True
            try:
                values = (
                    is_prefilling.tolist()
                    if hasattr(is_prefilling, "tolist")
                    else list(is_prefilling)
                )
            except Exception:
                values = None
            if values:
                recognized = True
                if any(bool(value) for value in values):
                    has_prefill = True
                elif meta_active is True:
                    # Positive decode evidence: explicit is_prefilling all
                    # false for an active batch.  Do not infer this from token
                    # count alone when the tensor is unreadable/empty.
                    has_decode = True
                elif meta_active is None:
                    meta_unknown = True
            elif meta_active is not False:
                meta_unknown = True
        num_prefills = getattr(meta, "num_prefills", None)
        num_decodes = getattr(meta, "num_decodes", None)
        num_spec_decodes = getattr(meta, "num_spec_decodes", None)
        has_counts = (
            num_prefills is not None
            or num_decodes is not None
            or num_spec_decodes is not None
        )
        if has_counts:
            found = True
            recognized = True
            if meta_active is None:
                meta_unknown = True
            prefill_positive = False
            decode_positive = False
            if num_prefills is not None:
                try:
                    prefill_positive = int(num_prefills) > 0
                except (TypeError, ValueError):
                    prefill_positive = True
                if prefill_positive:
                    has_prefill = True
            for value in (num_decodes, num_spec_decodes):
                if value is not None:
                    try:
                        if int(value) > 0:
                            decode_positive = True
                    except (TypeError, ValueError):
                        pass
            if decode_positive:
                if meta_active is True:
                    has_decode = True
                else:
                    # A positive decode count with unreadable/zero actual
                    # tokens is inconsistent; never use it as an LL vote.
                    meta_unknown = True
            if (
                meta_active is True
                and not prefill_positive
                and not decode_positive
            ):
                # Counts are all zero while tokens exist: insufficient phase
                # evidence, not a pure decode vote.
                meta_unknown = True
        if meta_active is not False and not recognized:
            meta_unknown = True
        if meta_unknown:
            has_unknown_active = True
    pure_decode = bool(
        found
        and not has_prefill
        and has_decode
        and not has_unknown_active
    )
    return found, has_prefill, pure_decode


def _local_phase(ctx: object) -> tuple[bool, bool]:
    """Return (active, pure_decode) local evidence."""

    dummy_phase = _DUMMY_PHASE.get()
    if dummy_phase is not None:
        # Runner-authored dummy/profile contract (old v2 runner semantics):
        # uniform decode dummy -> LL; profile/non-uniform dummy -> HT.
        return True, dummy_phase == "decode"
    attn = getattr(ctx, "attn_metadata", None)
    found, has_prefill, pure_decode = _attention_phase(attn)
    if found:
        active = has_prefill or pure_decode
        if active:
            return True, pure_decode
        descriptor = getattr(ctx, "batch_descriptor", None)
        num_tokens = getattr(descriptor, "num_tokens", None)
        if num_tokens is not None:
            try:
                if int(num_tokens) > 0:
                    # Active but phase evidence is missing/ambiguous: fail
                    # closed to HT (never infer decode from token count or a
                    # uniform shape alone).  Real uniform dummies are covered
                    # by the runner _dummy_run ContextVar instead.
                    return True, False
            except (TypeError, ValueError):
                pass
        return False, False
    descriptor = getattr(ctx, "batch_descriptor", None)
    num_tokens = getattr(descriptor, "num_tokens", None)
    if num_tokens is not None:
        try:
            if int(num_tokens) > 0:
                # No usable phase metadata -> HT, not an implicit decode.
                return True, False
        except (TypeError, ValueError):
            pass
    return False, False


def _dp_phase_sync(
    vllm_config: object,
    local_active: bool,
    local_decode: bool,
    local_tokens: int = 0,
    ll_capacity: int | None = None,
    ht_capacity: int | None = None,
) -> bool:
    """HT unless every active DP rank reports pure decode (old auto contract)."""

    parallel = getattr(vllm_config, "parallel_config", None)
    if parallel is None:
        raise RuntimeError(
            "DeepEP auto DP phase synchronization requires parallel_config"
        )
    try:
        dp_size = int(getattr(parallel, "data_parallel_size", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "DeepEP auto DP phase synchronization has invalid "
            "data_parallel_size"
        ) from exc
    if dp_size <= 1:
        raise RuntimeError(
            "DeepEP auto DP phase synchronization requires DP>1"
        )
    # DP2 must fail closed: a local fallback here can make one rank enter LL
    # while the peer enters HT (or waits in all_reduce), which deadlocks the
    # next DeepEP collective.  Never catch and continue.
    import torch
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_dp_group

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "DeepEP auto cannot synchronize DP phase while a stream is "
            "capturing; FULL_DECODE_ONLY capture must use the FULL branch"
        )
    dp_group = get_dp_group()
    if dp_group is None:
        raise RuntimeError(
            "DeepEP auto DP2 phase synchronization requires a DP group"
        )
    actual_dp_size = getattr(dp_group, "world_size", None)
    if actual_dp_size is None:
        try:
            actual_dp_size = dp_group.cpu_group.size()
        except Exception as exc:
            raise RuntimeError(
                "DeepEP auto cannot determine the actual DP group size"
            ) from exc
    if int(actual_dp_size) != dp_size:
        raise RuntimeError(
            "DeepEP auto DP group size disagrees with parallel_config: "
            f"group={actual_dp_size}, config={dp_size}"
        )
    device = dp_group.device
    process_group = dp_group.device_group
    if bool(getattr(parallel, "disable_nccl_for_dp_synchronization", False)):
        device = "cpu"
        process_group = dp_group.cpu_group
    if process_group is None:
        raise RuntimeError(
            "DeepEP auto DP phase synchronization has no process group"
        )
    local_tokens = int(local_tokens or 0)
    over_ll = int(
        ll_capacity is not None and local_tokens > int(ll_capacity)
    )
    over_ht = int(
        ht_capacity is not None and local_tokens > int(ht_capacity)
    )
    # SUM is intentional for the first two columns (rank counts) and for the
    # over-limit flags.  Never SUM raw token counts: that would compare the
    # DP-wide sum against a per-rank capacity.
    evidence = torch.tensor(
        [
            int(local_active),
            int(local_active and local_decode),
            over_ll,
            over_ht,
        ],
        dtype=torch.int32,
        device=device,
    )
    dist.all_reduce(evidence, group=process_group)
    active_ranks, decode_ranks, over_ll_ranks, over_ht_ranks = (
        int(v) for v in evidence.cpu().tolist()
    )
    if over_ht_ranks > 0:
        # Every rank observes the same max after all_reduce, so all ranks
        # fail together rather than one rank exiting before/after dispatch.
        raise RuntimeError(
            "DeepEP auto group token capacity exceeded: "
            f"{over_ht_ranks} rank(s) exceed HT capacity={ht_capacity}"
        )
    if over_ll_ranks > 0:
        # Group-consistent fallback: if any rank's active batch is too large
        # for the decode-side LL buffer, all ranks use HT (or fail above if
        # also over HT capacity) instead of one rank raising alone.
        return False
    return active_ranks > 0 and decode_ranks == active_ranks


def _get_forward_context_or_raise(ctx: object):
    if ctx is None:
        raise RuntimeError(
            "DeepEP auto phase selection requires a live forward context"
        )
    return ctx


def choose_deepep_auto_low_latency(
    vllm_config: object | None = None,
    *,
    num_tokens: int | None = None,
    ll_capacity: int | None = None,
    ht_capacity: int | None = None,
) -> bool:
    """Select the per-forward DeepEP delegate.

    True means LL/masked experts; False means HT/contiguous experts.
    The result is cached on the ForwardContext so all MoE layers of one
    forward observe the same mode (and only one DP phase reduction runs).
    """

    from vllm.forward_context import get_forward_context

    ctx = _get_forward_context_or_raise(get_forward_context())
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        raise RuntimeError(
            "DeepEP auto phase selection requires the current VllmConfig"
        )
    if ll_capacity is None:
        ll_capacity = engine_auto_ll_capacity(vllm_config)
    if ht_capacity is None:
        ht_capacity = getattr(
            getattr(vllm_config, "scheduler_config", None),
            "max_num_batched_tokens",
            None,
        )
    try:
        ll_capacity = int(ll_capacity)
        ht_capacity = int(ht_capacity)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "DeepEP auto requires positive integer HT/LL capacities; got "
            f"ll={ll_capacity!r}, ht={ht_capacity!r}"
        ) from exc
    if ll_capacity <= 0 or ht_capacity <= 0 or ll_capacity > ht_capacity:
        raise RuntimeError(
            "DeepEP auto has invalid capacities: "
            f"ll={ll_capacity}, ht={ht_capacity}"
        )
    mode = getattr(ctx, "cudagraph_runtime_mode", None)
    if mode is None:
        raise RuntimeError(
            "DeepEP auto requires an explicit cudagraph runtime mode; "
            "ForwardContext.cudagraph_runtime_mode is missing"
        )
    mode_name = getattr(mode, "name", str(mode))
    if mode_name not in (
        "FULL",
        "FULL_DECODE_ONLY",
        "PIECEWISE",
        "FULL_AND_PIECEWISE",
        "NONE",
    ):
        raise RuntimeError(
            f"DeepEP auto does not recognize cudagraph runtime mode {mode!r}"
        )
    # Ported from vllm_hcu 0.28.1 forward_context_runtime.py: upstream calls
    # FULL warmup/capture forwards with cudagraph_runtime_mode=NONE; the
    # capture wrapper exposes the real descriptor mode via this ContextVar.
    effective_mode_name = mode_name
    capture_mode = _CAPTURE_MODE.get()
    if mode_name == "NONE" and capture_mode is not None:
        capture_name = getattr(capture_mode, "name", str(capture_mode))
        if capture_name == "FULL":
            effective_mode_name = "FULL"
    cached = getattr(ctx, "_hcu_deepep_auto_low_latency", None)
    if cached is not None:
        cached_mode = getattr(ctx, "_hcu_deepep_auto_mode", None)
        if cached_mode is not None and cached_mode != effective_mode_name:
            raise RuntimeError(
                "DeepEP auto runtime mode changed within one forward: "
                f"{cached_mode} -> {effective_mode_name}"
            )
        # Validate the cached decision's capacity contract for this layer too;
        # do not blindly return a mode cached by an earlier layer/call.
        if num_tokens is not None:
            if ht_capacity is not None and int(num_tokens) > int(ht_capacity):
                raise RuntimeError(
                    "DeepEP auto cached decision exceeds HT capacity: "
                    f"{num_tokens} > {ht_capacity}"
                )
            if bool(cached) and ll_capacity is not None and int(num_tokens) > int(ll_capacity):
                raise RuntimeError(
                    "DeepEP auto cached LL decision exceeds LL capacity: "
                    f"{num_tokens} > {ll_capacity}"
                )
        return bool(cached)
    if effective_mode_name in ("FULL", "FULL_DECODE_ONLY"):
        # The 0.33 V2 runner synchronizes cudagraph_mode across DP ranks by
        # taking the minimum (dp_utils._run_ar/_post_process_cudagraph_mode and
        # dispatch_cg_and_sync_dp), so all DP ranks enter FULL together and
        # the synced bucket shape is identical.  Still enforce the capacities.
        if num_tokens is not None:
            if ht_capacity is not None and int(num_tokens) > int(ht_capacity):
                raise RuntimeError(
                    "DeepEP auto FULL bucket exceeds HT capacity: "
                    f"{num_tokens} > {ht_capacity}"
                )
            if ll_capacity is not None and int(num_tokens) > int(ll_capacity):
                raise RuntimeError(
                    "DeepEP auto FULL bucket exceeds LL capacity: "
                    f"{num_tokens} > {ll_capacity}"
                )
        result = True
    elif effective_mode_name in ("PIECEWISE", "FULL_AND_PIECEWISE"):
        # Unsupported capture contract: dynamic auto must be normalized to
        # FULL_DECODE_ONLY or NONE before model initialization.  Keeping this
        # fail-closed prevents HT from being captured as PIECEWISE.
        raise RuntimeError(
            "DeepEP auto does not support PIECEWISE capture; "
            "use --compilation-config with FULL_DECODE_ONLY or NONE"
        )
    else:
        local_active, local_decode = _local_phase(ctx)
        if not local_active and num_tokens is not None and int(num_tokens) > 0:
            # Tokens exist but phase metadata is unavailable -> HT fail-safe.
            local_active = True
            local_decode = False
        result = _dp_phase_sync(
            vllm_config,
            local_active,
            local_decode,
            local_tokens=int(num_tokens or 0),
            ll_capacity=ll_capacity,
            ht_capacity=ht_capacity,
        )
    # Cache writes are part of the per-forward contract; do not swallow a
    # failure that would otherwise cause a DP reduction per MoE layer.
    setattr(ctx, "_hcu_deepep_auto_low_latency", bool(result))
    setattr(ctx, "_hcu_deepep_auto_mode", effective_mode_name)
    setattr(ctx, "deepep_auto_use_low_latency", bool(result))
    trace_spec = getattr(vllm_config, "speculative_config", None)
    trace_parallel = getattr(vllm_config, "parallel_config", None)
    _trace_log(
        "DeepEP auto delegate=%s mode=%s raw_mode=%s tokens=%s "
        "spec=%s:%s dp_rank=%s",
        "LL" if result else "HT",
        effective_mode_name,
        mode_name,
        num_tokens,
        getattr(trace_spec, "method", None),
        getattr(trace_spec, "num_speculative_tokens", None),
        getattr(trace_parallel, "data_parallel_rank", None),
    )
    logger.debug(
        "DeepEP auto delegate=%s mode=%s",
        "LL" if result else "HT",
        effective_mode_name,
    )
    return bool(result)


def validate_auto_graph_mode(vllm_config: object) -> object:
    """Final graph contract check at model/kernel construction."""

    compilation = getattr(vllm_config, "compilation_config", None)
    mode = getattr(compilation, "cudagraph_mode", None)
    try:
        from vllm.config.compilation import CUDAGraphMode

        if isinstance(mode, str):
            mode = CUDAGraphMode[mode]
        allowed = (CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.NONE)
    except Exception:
        allowed = ("FULL_DECODE_ONLY", "NONE")
    if mode not in allowed:
        raise ValueError(
            "DeepEP auto requires the final cudagraph mode to be "
            f"FULL_DECODE_ONLY or NONE, got {mode!r}; refusing to capture "
            "HT or a mixed graph under LL"
        )
    if mode == allowed[0]:
        capacity = engine_auto_ll_capacity(vllm_config)
        sizes = list(getattr(compilation, "cudagraph_capture_sizes", None) or ())
        oversized = [int(size) for size in sizes if int(size) > capacity]
        if oversized:
            scheduler = getattr(vllm_config, "scheduler_config", None)
            spec = getattr(vllm_config, "speculative_config", None)
            raise ValueError(
                "DeepEP auto FULL_DECODE_ONLY buckets exceed the decode-side "
                f"LL capacity {capacity}: {oversized}; "
                f"max_num_seqs={getattr(scheduler, 'max_num_seqs', None)}, "
                "max_num_batched_tokens="
                f"{getattr(scheduler, 'max_num_batched_tokens', None)}, "
                "num_speculative_tokens="
                f"{getattr(spec, 'num_speculative_tokens', None)}"
            )
        max_size = getattr(compilation, "max_cudagraph_capture_size", None)
        if max_size is not None and int(max_size) > capacity:
            raise ValueError(
                "DeepEP auto max_cudagraph_capture_size "
                f"{max_size} exceeds the decode-side LL capacity {capacity}"
            )
    return mode


def validate_auto_final_config(vllm_config: object) -> int:
    """Validate final VllmConfig produced by EngineArgs.create_engine_config."""

    mode = validate_auto_graph_mode(vllm_config)
    capacity = engine_auto_ll_capacity(vllm_config)
    logger.info(
        "DeepEP auto final config: mode=%s, ll_capacity=%d, "
        "capture_sizes=%s",
        getattr(mode, "name", mode),
        capacity,
        getattr(
            getattr(vllm_config, "compilation_config", None),
            "cudagraph_capture_sizes",
            None,
        ),
    )
    return capacity


def claim_ll_buffer_cleanup(buffer: object) -> bool:
    """True only for the first LL dispatch on this buffer in this forward.

    Shared HT/LL buffers can contain HT leftovers.  Clean once per forward
    (captured into a FULL graph when capturing), not once per MoE layer.
    """

    try:
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )
    except Exception as exc:
        raise RuntimeError(
            "DeepEP auto LL buffer cleanup requires the vLLM forward context"
        ) from exc
    if not is_forward_context_available():
        raise RuntimeError(
            "DeepEP auto LL buffer cleanup called outside a forward context"
        )
    context = get_forward_context()
    cleaned = getattr(context, "_hcu_deepep_ll_cleaned_buffers", None)
    if cleaned is None:
        cleaned = set()
        context._hcu_deepep_ll_cleaned_buffers = cleaned
    key = id(buffer)
    if key in cleaned:
        return False
    cleaned.add(key)
    return True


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

        def _make_add_cli_args(original):
            @functools.wraps(original)
            def add_cli_args(parser, *args, **kwargs):
                result = original(parser, *args, **kwargs)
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
            return add_cli_args

        setattr(cls, "add_cli_args", staticmethod(_make_add_cli_args(original_add)))

    original_create = EngineArgs.create_engine_config
    if not getattr(original_create, "_hcu_deepep_auto_patched", False):

        @functools.wraps(original_create)
        def create_engine_config(self, *args, **kwargs):
            # Covers EngineArgs instances created before the plugin was
            # activated (e.g. the first CLI construction that triggered
            # general-plugin discovery inside EngineArgs.__post_init__).
            _normalize_engine_args(self)
            config = original_create(self, *args, **kwargs)
            if marker_from_config(config):
                # Final target config is authoritative: recompute/rewrite the
                # engine-wide LL capacity sidecar, then normalize graph mode
                # and capture buckets (covers O2 defaults and independent
                # --cudagraph-capture-sizes/--max-cudagraph-capture-size).
                additional = getattr(config, "additional_config", None)
                if not isinstance(additional, dict):
                    additional = {}
                    config.additional_config = additional
                hcu = additional.get("hcu")
                if not isinstance(hcu, dict):
                    hcu = {}
                    additional["hcu"] = hcu
                hcu["deepep_auto_ll_capacity"] = int(
                    auto_ll_capacity_from_config(config)
                )
                _normalize_final_compilation(config)
                validate_auto_final_config(config)
            return config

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
            bound = inspect.signature(original_make).bind(*args, **kwargs)
            bound.apply_defaults()
            result = original_make(*args, **kwargs)
            if result.use_ep and marker_from_config(None):
                parallel = bound.arguments.get("vllm_parallel_config")
                backend = getattr(parallel, "all2all_backend", None)
                if backend != UPSTREAM_BACKEND:
                    raise ValueError(
                        "HCU deepep_auto requires the upstream "
                        f"ParallelConfig.all2all_backend={UPSTREAM_BACKEND!r}, "
                        f"got {backend!r}"
                    )
                if getattr(result, "all2all_backend", None) != UPSTREAM_BACKEND:
                    raise ValueError(
                        "HCU deepep_auto upstream make() did not preserve "
                        f"{UPSTREAM_BACKEND!r}: got "
                        f"{getattr(result, 'all2all_backend', None)!r}"
                    )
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
    def init(self, *args, **kwargs):
        # Forward the exact ABI unchanged for non-auto paths (no extra
        # keyword arguments even when the backend is not DeepEP auto).
        original_init(self, *args, **kwargs)
        if not marker_from_config(None):
            return
        if not getattr(self, "use_all2all", False):
            return
        if getattr(self, "all2all_manager", None) is None:
            return
        bound = inspect.signature(original_init).bind(self, *args, **kwargs)
        bound.apply_defaults()
        tcp_store_group = bound.arguments.get("tcp_store_group")
        self.all2all_manager = new_auto_manager(self.cpu_group, tcp_store_group)

    init._hcu_deepep_auto_patched = True  # type: ignore[attr-defined]
    CudaCommunicator.__init__ = init


def _patch_qsa_phase_metadata() -> None:
    """Preserve CommonAttentionMetadata.is_prefilling on Qwen4 QSA metadata.

    The stock Qwen4 QSA builder keeps only four fields and drops the explicit
    is_prefilling vector.  GDN metadata has num_prefills/num_decodes, but the
    QSA layers need the explicit per-request phase for short-prefill/spec
    decode disambiguation and for dummy decode batches.
    """

    try:
        from hcu_vllm_das.qwen4.compat033_qsa import Qwen4ExpQSAMetadataBuilder
    except Exception:
        logger.warning(
            "DeepEP auto: Qwen4 QSA metadata builder is unavailable; "
            "explicit is_prefilling evidence will rely on GDN metadata only"
        )
        return
    original_build = Qwen4ExpQSAMetadataBuilder.build
    if not getattr(original_build, "_hcu_phase_patched", False):

        @functools.wraps(original_build)
        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            metadata = original_build(
                self,
                common_prefix_len,
                common_attn_metadata,
                fast_build=fast_build,
            )
            is_prefilling = getattr(
                common_attn_metadata, "is_prefilling", None
            )
            if is_prefilling is not None:
                # Qwen4ExpQSAMetadata is a writable dataclass; failure to
                # attach explicit phase evidence must not be silently ignored.
                setattr(metadata, "is_prefilling", is_prefilling)
                hits = int(_HOOK_REPORT.get("qsa_build_hits", 0)) + 1
                _HOOK_REPORT["qsa_build_hits"] = hits
                if hits == 1:
                    _trace_log("DeepEP auto QSA phase hook hit")
            return metadata

        build._hcu_phase_patched = True  # type: ignore[attr-defined]
        Qwen4ExpQSAMetadataBuilder.build = build
        _HOOK_REPORT["qsa_phase"] = True

    original_update = Qwen4ExpQSAMetadataBuilder.update_block_table
    if not getattr(original_update, "_hcu_phase_patched", False):

        @functools.wraps(original_update)
        def update_block_table(self, metadata, blk_table, slot_mapping):
            is_prefilling = getattr(metadata, "is_prefilling", None)
            updated = original_update(self, metadata, blk_table, slot_mapping)
            if is_prefilling is not None:
                setattr(updated, "is_prefilling", is_prefilling)
                _HOOK_REPORT["qsa_update_hits"] = (
                    int(_HOOK_REPORT.get("qsa_update_hits", 0)) + 1
                )
            return updated

        update_block_table._hcu_phase_patched = True  # type: ignore[attr-defined]
        Qwen4ExpQSAMetadataBuilder.update_block_table = update_block_table


def _patch_runner_dummy_phase() -> None:
    """Inject dummy/profile phase evidence around GPUModelRunner._dummy_run."""

    candidates = (
        ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner"),
        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner"),
    )
    for module_name, class_name in candidates:
        try:
            module = __import__(module_name, fromlist=[class_name])
            runner_cls = getattr(module, class_name)
        except Exception:
            continue
        original = getattr(runner_cls, "_dummy_run", None)
        if original is None or getattr(original, "_hcu_phase_patched", False):
            continue

        original_signature = inspect.signature(original)

        @functools.wraps(original)
        def dummy_run(
            self,
            *args,
            _original=original,
            _signature=original_signature,
            **kwargs,
        ):
            bound = _signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            uniform_decode = bool(
                bound.arguments.get("uniform_decode", False)
            )
            is_profile = bool(bound.arguments.get("is_profile", False))
            # Profile runs and non-uniform dummies always contribute HT
            # (prefill) evidence; only real uniform decode dummies are LL.
            phase = "decode" if (uniform_decode and not is_profile) else "prefill"
            token = _DUMMY_PHASE.set(phase)
            try:
                result = _original(self, *args, **kwargs)
            finally:
                _DUMMY_PHASE.reset(token)
            # Count a real completed hook hit only after the original returns.
            hits = int(_HOOK_REPORT.get("runner_dummy_hits", 0)) + 1
            _HOOK_REPORT["runner_dummy_hits"] = hits
            if hits == 1:
                _trace_log(
                    "DeepEP auto runner dummy phase hook hit: phase=%s",
                    phase,
                )
            return result

        dummy_run._hcu_phase_patched = True  # type: ignore[attr-defined]
        runner_cls._dummy_run = dummy_run
        _HOOK_REPORT["runner_dummy"] = (
            int(_HOOK_REPORT.get("runner_dummy", 0)) + 1
        )


def _patch_cudagraph_capture() -> None:
    """Port of 0.28.1 patch_mrv2_cudagraph_stream capture-mode scope.

    vLLM 0.33 calls FULL warmup/capture forwards with mode=NONE.  Wrap
    CudaGraphManager.capture's create_forward_fn so choose() sees the real
    descriptor cg_mode (FULL -> LL) instead of entering DP phase sync inside
    capture.  The current 0.33 core already passes a dedicated capture stream
    to torch.cuda.graph, so the old stream wrapper is not needed.
    """

    try:
        from vllm.v1.worker.gpu import cudagraph_utils
    except Exception:
        logger.warning(
            "DeepEP auto: vLLM CudaGraphManager capture module is unavailable"
        )
        return
    manager_cls = getattr(cudagraph_utils, "CudaGraphManager", None)
    if manager_cls is None:
        return
    original_capture = getattr(manager_cls, "capture", None)
    if original_capture is None or getattr(
        original_capture, "_hcu_auto_capture_patched", False
    ):
        return

    @functools.wraps(original_capture)
    def capture_with_mode_scope(self, create_forward_fn, *args, **kwargs):
        def create_forward(desc, warmup):
            forward = create_forward_fn(desc, warmup)
            capture_mode = getattr(desc, "cg_mode", None)

            @functools.wraps(forward)
            def forward_with_capture_mode(*forward_args, **forward_kwargs):
                with _deepep_auto_capture_mode_scope(capture_mode):
                    return forward(*forward_args, **forward_kwargs)

            return forward_with_capture_mode

        return original_capture(self, create_forward, *args, **kwargs)

    capture_with_mode_scope._hcu_auto_capture_patched = True  # type: ignore[attr-defined]
    manager_cls.capture = capture_with_mode_scope
    _HOOK_REPORT["cudagraph_capture"] = True


def _patch_step_trace() -> None:
    """Per-step trace-only instrumentation for GPU correctness evidence."""

    candidates = (
        "vllm.v1.worker.gpu.model_runner",
        "vllm.v1.worker.gpu_model_runner",
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator",
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator",
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator",
    )
    for module_name in candidates:
        try:
            module = __import__(module_name, fromlist=["GPUModelRunner"])
        except Exception:
            continue
        original_dispatch = getattr(module, "dispatch_cg_and_sync_dp", None)
        if original_dispatch is not None and not getattr(
            original_dispatch, "_hcu_trace_patched", False
        ):
            dispatch_signature = inspect.signature(original_dispatch)

            @functools.wraps(original_dispatch)
            def dispatch_trace_wrapper(
                *args,
                _original=original_dispatch,
                _signature=dispatch_signature,
                **kwargs,
            ):
                bound = _signature.bind(*args, **kwargs)
                bound.apply_defaults()
                desc, sync = _original(*args, **kwargs)
                if os.environ.get("VLLM_HCU_DEEPEP_AUTO_TRACE", "0") == "1":
                    caller = inspect.currentframe().f_back
                    runner = (
                        caller.f_locals.get("self") if caller is not None else None
                    )
                    cfg = getattr(runner, "vllm_config", None)
                    spec = getattr(cfg, "speculative_config", None)
                    model = getattr(runner, "model", None)
                    dummy = (
                        caller.f_locals.get("dummy_run")
                        if caller is not None
                        else None
                    )
                    profile = (
                        caller.f_locals.get("is_profile")
                        if caller is not None
                        else None
                    )
                    _trace_log(
                        "DeepEP auto dp_step rank=%s/%s runner=%s model=%s "
                        "spec=%s:%s dummy=%s profile=%s raw_tokens=%s "
                        "reqs=%s uniform=%s -> mode=%s synced_tokens=%s "
                        "synced_reqs=%s eager=%s",
                        bound.arguments.get("dp_rank"),
                        bound.arguments.get("dp_size"),
                        type(runner).__name__,
                        type(model).__name__,
                        getattr(spec, "method", None),
                        getattr(spec, "num_speculative_tokens", None),
                        dummy,
                        profile,
                        bound.arguments.get("num_tokens"),
                        bound.arguments.get("num_reqs"),
                        bound.arguments.get("uniform_token_count"),
                        getattr(desc.cg_mode, "name", desc.cg_mode),
                        getattr(desc, "num_tokens", None),
                        getattr(desc, "num_reqs", None),
                        getattr(sync, "eager", None),
                    )
                return desc, sync

            dispatch_trace_wrapper._hcu_trace_patched = True  # type: ignore[attr-defined]
            module.dispatch_cg_and_sync_dp = dispatch_trace_wrapper

        runner_cls = getattr(module, "GPUModelRunner", None)
        original_execute = (
            getattr(runner_cls, "execute_model", None)
            if runner_cls is not None
            else None
        )
        if original_execute is not None and not getattr(
            original_execute, "_hcu_trace_patched", False
        ):

            @functools.wraps(original_execute)
            def execute_trace_wrapper(
                self, *args, _original=original_execute, **kwargs
            ):
                before = _trace_clean_total()
                result = _original(self, *args, **kwargs)
                after = _trace_clean_total()
                if os.environ.get("VLLM_HCU_DEEPEP_AUTO_TRACE", "0") == "1":
                    cfg = getattr(self, "vllm_config", None)
                    spec = getattr(cfg, "speculative_config", None)
                    try:
                        import torch

                        alloc = torch.cuda.max_memory_allocated() / float(
                            1 << 30
                        )
                        reserved = torch.cuda.max_memory_reserved() / float(
                            1 << 30
                        )
                    except Exception:
                        alloc = -1.0
                        reserved = -1.0
                    _trace_log(
                        "DeepEP auto step_end runner=%s model=%s spec=%s:%s "
                        "dummy=%s clean_delta=%d clean_total=%d "
                        "max_alloc=%.2fGiB max_reserved=%.2fGiB",
                        type(self).__name__,
                        type(getattr(self, "model", None)).__name__,
                        getattr(spec, "method", None),
                        getattr(spec, "num_speculative_tokens", None),
                        kwargs.get("dummy_run"),
                        after - before,
                        after,
                        alloc,
                        reserved,
                    )
                return result

            execute_trace_wrapper._hcu_trace_patched = True  # type: ignore[attr-defined]
            runner_cls.execute_model = execute_trace_wrapper


def deep_auto_hook_report() -> dict[str, object]:
    """Snapshot of the installed Qwen4/runner hooks (for auto init logging)."""

    return dict(_HOOK_REPORT)


def install_deepep_auto() -> None:
    """Install all hooks once during Qwen4 extension activation."""

    global _installed
    with _install_lock:
        if _installed:
            return
        if os.environ.get("VLLM_HCU_DEEPEP_AUTO_TRACE", "0") == "1":
            logging.getLogger("hcu_vllm_das").setLevel(logging.INFO)
        _patch_engine_args()
        _patch_moe_parallel_config()
        _patch_communicator()
        _patch_qsa_phase_metadata()
        _patch_runner_dummy_phase()
        _patch_cudagraph_capture()
        if os.environ.get("VLLM_HCU_DEEPEP_AUTO_TRACE", "0") == "1":
            _patch_step_trace()
        _trace_log("DeepEP auto hooks: %s", deep_auto_hook_report())
        _installed = True


__all__ = [
    "AUTO_BACKEND",
    "UPSTREAM_BACKEND",
    "auto_requested",
    "claim_ll_buffer_cleanup",
    "choose_deepep_auto_low_latency",
    "deep_auto_hook_report",
    "engine_auto_ll_capacity",
    "install_deepep_auto",
    "marker_from_config",
    "new_auto_manager",
    "validate_auto_graph_mode",
]
