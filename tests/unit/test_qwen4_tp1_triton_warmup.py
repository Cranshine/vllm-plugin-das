# SPDX-License-Identifier: Apache-2.0
"""Check which existing kernels are requested at load time, without a GPU."""
import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest


ROOT = Path(__file__).resolve().parents[2] / "adapter_extension/src/hcu_vllm_das/qwen4"


def load(filename, names, **objects):
    path = ROOT / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in tree.body} == set(names)
    objects["__package__"] = "fake_qwen4"
    exec(compile(tree, str(path), "exec"), objects)
    return NS(**objects)


@pytest.fixture
def warmup(monkeypatch):
    class Quant:
        pass

    ct = ModuleType("fake_qwen4.ct_w4a8")
    ct.Qwen4CTW4A8Config = Quant
    monkeypatch.setitem(sys.modules, ct.__name__, ct)
    launches = []
    cuda = NS(is_current_stream_capturing=lambda: False)
    torch = NS(cuda=cuda, bfloat16="bf16", zeros=lambda shape, **kw: (shape, kw))
    api = load("low_latency_gfx936_swiglu.py", ["_warm_shared_silu", "_select_exact_grid"],
               torch=torch, _EXACT_GRID=True, shared_silu=launches.append)
    p = NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
           enable_expert_parallel=False)
    hf = NS(architectures=["Qwen4ExpForConditionalGeneration"])
    cfg = NS(parallel_config=p, model_config=NS(hf_config=hf), quant_config=Quant(),
             scheduler_config=NS(max_num_batched_tokens=8192))
    return api, cfg, launches


def test_missing_tile(warmup):
    api, cfg, launches = warmup
    api._warm_shared_silu(cfg, NS(is_cuda=True, device="cuda"))
    assert launches == [((1024, 1024), {"dtype": "bf16", "device": "cuda"})]
    assert [api._select_exact_grid(m, 512) for m in (16, 1024, 2048, 4096, 8192)] == [
        256, 512, 512, 2048, 2048]


@pytest.mark.parametrize("field,value", [
    ("tensor_parallel_size", 2), ("pipeline_parallel_size", 2),
    ("data_parallel_size", 2), ("enable_expert_parallel", True),
    ("architectures", ["Qwen4ExpMTP"]), ("max_num_batched_tokens", 512),
    ("quant_config", object()), ("capturing", True), ("exact_grid", False),
])
def test_skip_unrelated_profiles(warmup, field, value):
    api, cfg, launches = warmup
    api._warm_shared_silu(cfg, None)
    api._warm_shared_silu(cfg, NS(is_cuda=False))
    if field == "capturing":
        api.torch.cuda.is_current_stream_capturing = lambda: True
    elif field == "exact_grid":
        api._warm_shared_silu.__globals__["_EXACT_GRID"] = False
    else:
        for obj in (cfg, cfg.parallel_config, cfg.model_config.hf_config, cfg.scheduler_config):
            if hasattr(obj, field):
                setattr(obj, field, value)
                break
    api._warm_shared_silu(cfg, NS(is_cuda=True, device="cuda"))
    assert not launches


def test_private_head_warms_only_m3(warmup):
    env, _, calls = warmup
    torch = env.torch
    torch.Tensor = object
    x = NS(shape=(3, 2048), dtype=torch.bfloat16, is_cuda=True, ndim=2)
    weight = NS(new_zeros=lambda shape: x if shape == x.shape else None)
    head = NS(weight=weight, _hcu_head_int8_weight=object(), _hcu_head_int8_scale=object())
    api = load("low_latency_int8_head.py", ["_warm_private_draft_head", "_decode_int8_head"],
               torch=torch, _gfx936_draft_profile=True,
               project=lambda *a, **kw: calls.append((a, kw)))
    api._warm_private_draft_head(head)
    head._hcu_private_gfx936_draft = True
    api._warm_private_draft_head(head)
    torch.cuda.is_current_stream_capturing = lambda: True
    api._warm_private_draft_head(head)
    assert calls == [((x, head._hcu_head_int8_weight, head._hcu_head_int8_scale),
                      {"kind": "packed", "bn": 8, "warps": 1})]
