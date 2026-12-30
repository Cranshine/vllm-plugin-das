# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the sampled reader and the lifetime of its row map."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


SOURCE = (Path(__file__).resolve().parents[2] / "adapter_extension/src/hcu_vllm_das"
          / "qwen4/dmtp_sampled_read.py")
spec = spec_from_file_location("sampled_read", SOURCE)
api = module_from_spec(spec)
spec.loader.exec_module(api)


@pytest.mark.parametrize("field,value", [
    ("mode", NS(name="FULL")), ("mode", NS(name="PIECEWISE")), ("mode", None),
    ("skip", True), ("skip", None), ("tokens", 4095), ("tokens", 8193),
    ("requests", 0), ("requests", 1), ("requests", 33), ("num_actual_tokens", 4095),
    ("num_decode_tokens", 0), ("num_decode_tokens", 4096),
    ("max_query_len", 4), ("max_seq_len", 2048), ("dtype", torch.int32),
    ("is_cuda", False), ("ndim", 2), ("shape", (1,)), ("capturing", True),
])
def test_admission(monkeypatch, field, value):
    meta = NS(num_actual_tokens=4096, num_decode_tokens=8, max_query_len=4088, max_seq_len=61440)
    ids = NS(dtype=torch.int64, ndim=1, is_cuda=True, shape=(32,))
    kw = dict(mode=NS(name="NONE"), skip=False, requests=3, tokens=4096,
              metadata=meta, indices=ids)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert api._can_sample(**kw)
    if field in kw:
        kw[field] = value
    elif field == "capturing":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    else:
        setattr(meta if hasattr(meta, field) else ids, field, value)
    assert not api._can_sample(**kw)


@pytest.mark.parametrize("rejected", [0, 1, 2, 3])
def test_reader_and_projection_follow_valid_rows(rejected):
    # A four-row verification, a chunked prompt and a second verification.
    # The production gate admits 4096..8192. Exercise the same row operations
    # with a compact CPU fixture to avoid constructing a model or starting CUDA.
    n = 24
    rows = torch.tensor([3 - rejected, 19, 23 - rejected], dtype=torch.long)
    plan = api._SampleRows(rows, n)
    owners = torch.arange(n, dtype=torch.int32) // 4
    owners[4:20].fill_(1)
    owners[20:].fill_(2)
    query = torch.arange(1, n + 1, dtype=torch.bfloat16)[:, None, None].expand(-1, 16, 256)
    cache = torch.arange(2 * 256).view(1, 1, 2, 256)
    index = torch.arange(n, dtype=torch.int32)[:, None].expand(-1, 2051)
    table = object()
    seen = []

    def vendor(q, k, v, ids, block_table, reqs, *, out, **kw):
        assert k is cache and v is cache and block_table is table
        assert kw == {"kv_cache_dtype": "fp8_e5m2"}
        assert q.shape == (512, 16, 256) and ids.shape == (512, 2051)
        assert torch.equal(reqs[:3], torch.arange(3))
        assert torch.equal(ids[:3, 0], rows)
        assert torch.all(ids[3:, 0] == rows[-1])
        assert torch.all(reqs[3:] == 2)
        assert torch.equal(q[:, 0, 0], ids[:, 0] + 1)
        out.copy_(q)
        seen.append("read")

    def project(x):
        seen.append(x.shape[0])
        return x[:, :2048] * 2, None

    out = torch.zeros_like(query)
    assert plan.read(vendor, query, cache, cache, index, table, owners, out,
                     kv_cache_dtype="fp8_e5m2")
    restored, bias = plan.project(project, out.view(n, -1))
    assert restored.shape == (n, 2048) and bias is None
    assert torch.equal(restored[rows], query.reshape(n, -1)[rows, :2048] * 2)
    mask = torch.ones(n, dtype=torch.bool)
    mask[rows] = False
    assert not torch.count_nonzero(restored[mask])
    assert seen == ["read", 512]


def test_no_projection_compaction_after_reader_fallback():
    plan = api._SampleRows(torch.tensor([1]), 4)
    x = torch.ones((4, 4096))
    assert not plan.read(None, x, None, None, None, None, None, None)
    assert plan.project(lambda y: y, x) is x


def test_step_cleanup_and_bypass(monkeypatch):
    impl = NS()
    layer = NS(impl=impl, indexer=NS(raw_key_cache=NS(prefix="draft")),
               o_proj=NS(forward=lambda x: x))
    seen = []

    def prefill(*args, **kw):
        step = impl._hcu_dmtp_rows.get()
        seen.append(step is not None)
        if step is not None:
            assert torch.equal(step.rows, torch.tensor([2, 4095]))
            raise RuntimeError("downstream error")
        return "native"

    def propose(batch, **kw):
        return helper._prefill(2, batch.num_tokens, {}, {}, skip_sample=kw.get("skip", False),
                               mm_inputs=kw.get("mm_inputs"))

    helper = NS(propose=propose, _prefill=prefill, pcp_manager=None,
                last_token_indices=torch.tensor([2, 4095]))
    api._bind(helper, layer)
    monkeypatch.setattr(api, "_can_sample", lambda mode, skip, *args: not skip)
    flags = dict(dummy_run=False, is_profile=False, skip_attn_for_dummy_run=False,
                 num_speculative_tokens=1)

    def call(tokens=4096, **kw):
        return helper.propose(NS(num_tokens=tokens), **(flags | kw))

    with pytest.raises(RuntimeError, match="downstream error"):
        call()
    assert impl._hcu_dmtp_rows.get() is None
    assert helper._prefill(2, 4096, {}, {}, skip_sample=False) == "native"
    assert call(dummy_run=True) == "native"
    assert call(is_profile=True) == "native"
    assert call(skip_attn_for_dummy_run=True) == "native"
    assert call(num_speculative_tokens=0) == "native"
    assert call(tokens=128) == "native"
    assert call(skip=True) == "native"
    assert call(mm_inputs=object()) == "native"
    helper.pcp_manager = object()
    assert call() == "native"
    assert layer.o_proj.forward("plain") == "plain"
    assert seen == [True] + [False] * 9
