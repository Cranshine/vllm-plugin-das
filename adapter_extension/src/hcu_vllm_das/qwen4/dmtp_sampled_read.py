# SPDX-License-Identifier: Apache-2.0
"""Read just the sampled rows of the single-step Qwen4 DMTP helper.

Core still selects every row and updates all KV/ring state. Only the reader
and output linear may shrink: HC and routed experts keep the original geometry.
"""
from contextvars import ContextVar
from functools import wraps

import torch


# The FP8 reader changes its reduction below this tile (including at 256).
_READER_ROWS = 512


def _can_sample(mode, skip, requests, tokens, metadata, indices):
    return (
        getattr(mode, "name", None) == "NONE"
        and skip is False
        and 2 <= requests <= 32
        and 4096 <= tokens <= 8192
        and getattr(metadata, "num_actual_tokens", None) == tokens
        and 0 < getattr(metadata, "num_decode_tokens", 0) < tokens
        and getattr(metadata, "max_query_len", 0) >= 512
        and getattr(metadata, "max_seq_len", 0) >= 2051
        and indices.is_cuda and indices.dtype == torch.int64
        and indices.ndim == 1 and indices.shape[0] >= requests
        and not torch.cuda.is_current_stream_capturing()
    )


class _SampleRows:
    def __init__(self, rows, tokens):
        self.rows = rows
        self.tokens = tokens
        self.padded = None

    def read(self, vendor, query, key, value, indices, table, owners, output, **scales):
        if (self.padded is not None or query.shape != (self.tokens, 16, 256)
                or key.shape[-2:] != (2, 256) or value.shape != key.shape
                or indices.shape != (self.tokens, 2051)
                or owners.shape[0] < self.tokens or output.shape != query.shape
                or self.rows.device != query.device or query.dtype != torch.bfloat16):
            return False
        # Repeat a real, already selected row. In particular a tail rejected by
        # verification must not become the sample for its request.
        n = self.rows.shape[0]
        padded = torch.cat((self.rows, self.rows[-1:].expand(_READER_ROWS - n)))
        q = query.index_select(0, padded)
        out = torch.zeros_like(q)
        vendor(q, key, value, indices.index_select(0, padded), table,
               owners.index_select(0, padded), out=out, **scales)
        # The ordinary attention path has already zeroed the full output.
        output.index_copy_(0, self.rows, out[:n])
        self.padded = padded
        return True

    def project(self, original, x):
        if self.padded is None or x.shape != (self.tokens, 4096):
            return original(x)
        result, bias = original(x.index_select(0, self.padded))
        full = result.new_zeros((self.tokens, result.shape[1]))
        full.index_copy_(0, self.rows, result[:self.rows.shape[0]])
        return full, bias


def _bind(helper, layer):
    # Scope the device indices to this helper's eager call. Neither target
    # attention nor the second-stage DFlash reader shares this context.
    active = ContextVar("qwen4_dmtp_rows", default=None)
    real_batch = ContextVar("qwen4_dmtp_real_batch", default=False)
    propose = helper.propose
    prefill = helper._prefill
    project = layer.o_proj.forward

    @wraps(propose)
    def sampled_propose(input_batch, *args, **kw):
        # Only the outer call knows whether this is a profile or dummy pass.
        # Do not infer this from NONE: profiling also requests eager execution.
        if (not 4096 <= input_batch.num_tokens <= 8192
                or kw.get("dummy_run") is not False or kw.get("is_profile") is not False
                or kw.get("skip_attn_for_dummy_run") is not False
                or kw.get("num_speculative_tokens") != 1 or torch.compiler.is_compiling()):
            return propose(input_batch, *args, **kw)
        token = real_batch.set(True)
        try:
            return propose(input_batch, *args, **kw)
        finally:
            real_batch.reset(token)

    @wraps(prefill)
    def sampled_prefill(num_reqs, num_tokens, attn_metadata, slot_mappings, *args, **kw):
        if not real_batch.get():
            return prefill(num_reqs, num_tokens, attn_metadata, slot_mappings, *args, **kw)
        metadata = (attn_metadata.get(layer.indexer.raw_key_cache.prefix)
                    if isinstance(attn_metadata, dict) else None)
        step = None
        if (not args and kw.get("mm_inputs") is None and helper.pcp_manager is None
                and _can_sample(kw.get("cudagraph_runtime_mode"), kw.get("skip_sample"),
                                num_reqs, num_tokens, metadata, helper.last_token_indices)):
            step = _SampleRows(helper.last_token_indices[:num_reqs], num_tokens)
        token = active.set(step)
        try:
            return prefill(num_reqs, num_tokens, attn_metadata, slot_mappings, *args, **kw)
        finally:
            active.reset(token)

    @wraps(project)
    def sampled_projection(*args, **kw):
        if len(args) != 1 or kw or torch.compiler.is_compiling():
            return project(*args, **kw)
        x = args[0]
        step = active.get()
        return project(x) if step is None else step.project(project, x)

    layer.impl._hcu_dmtp_rows = active
    layer.o_proj.forward = sampled_projection
    helper._prefill = sampled_prefill
    helper.propose = sampled_propose


def install_sampled_read(helper, config):
    from vllm import envs
    from .ct_w4a8 import Qwen4CTW4A8Config

    p = config.parallel_config
    if (type(config.quant_config) is not Qwen4CTW4A8Config
            or config.lora_config is not None or envs.VLLM_BATCH_INVARIANT
            or config.speculative_config.num_speculative_tokens != 3
            or p.tensor_parallel_size != 1 or p.pipeline_parallel_size != 1
            or p.data_parallel_size != 1 or p.enable_expert_parallel
            or getattr(p, "prefill_context_parallel_size", 1) != 1
            or getattr(p, "decode_context_parallel_size", 1) != 1
            or getattr(p, "use_ubatching", False)
            or getattr(helper, "num_speculative_steps", None) != 1
            or not all(hasattr(helper, name) for name in (
                "_prefill", "propose", "pcp_manager", "last_token_indices"))
            or type(helper.model).__name__ != "Qwen4ExpMTP"):
        return
    model = getattr(helper.model, "model", None)
    if (getattr(model, "num_mtp_layers", 0) != 1 or len(model.layers) != 1
            or getattr(model, "use_hc_sequence_parallel", True)):
        return
    layer = getattr(model.layers[0], "self_attn", None)
    impl = getattr(layer, "impl", None)
    proj = getattr(layer, "o_proj", None)
    weight = getattr(proj, "weight", None)
    if (getattr(impl, "_hcu_qsa_reader", None) is None
            or getattr(impl, "_stable_prefix", False) or hasattr(impl, "_hcu_dmtp_rows")
            or getattr(impl, "kv_cache_dtype", None) != "fp8_e5m2" or weight is None
            or weight.dtype != torch.bfloat16 or not weight.is_cuda
            or weight.shape != (2048, 4096) or getattr(proj, "bias", None) is not None
            or not hasattr(getattr(getattr(layer, "indexer", None), "raw_key_cache", None), "prefix")
            or getattr(torch.cuda.get_device_properties(weight.device),
                       "gcnArchName", "").split(":")[0] != "gfx936"):
        return
    _bind(helper, layer)
