"""CPU-only regression tests for DeepEP auto final graph/capacity policy."""

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def normalize_final(monkeypatch):
    path = (
        Path(__file__).resolve().parents[2]
        / "adapter_extension/src/hcu_vllm_das/qwen4/deepep_auto.py"
    )
    tree = ast.parse(path.read_bytes(), filename=str(path))
    wanted = {
        "auto_ll_capacity_from_config",
        "engine_auto_ll_capacity",
        "_normalize_final_compilation",
    }
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in nodes} == wanted

    class CUDAGraphMode:
        FULL_AND_PIECEWISE = SimpleNamespace(name="FULL_AND_PIECEWISE")
        FULL = SimpleNamespace(name="FULL")
        FULL_DECODE_ONLY = SimpleNamespace(name="FULL_DECODE_ONLY")
        PIECEWISE = SimpleNamespace(name="PIECEWISE")
        NONE = SimpleNamespace(name="NONE")

    mod = types.ModuleType("vllm.config.compilation")
    mod.CUDAGraphMode = CUDAGraphMode
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.config", types.ModuleType("vllm.config"))
    monkeypatch.setitem(sys.modules, "vllm.config.compilation", mod)

    ns = {"CUDAGraphMode": CUDAGraphMode}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns, CUDAGraphMode


def _cfg(mode, sizes, max_size=1024, sidecar=512):
    return SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            cudagraph_capture_sizes=sizes,
            max_cudagraph_capture_size=max_size,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=128, max_num_batched_tokens=8192
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        additional_config={"hcu": {"deepep_auto": True, "deepep_auto_ll_capacity": sidecar}},
    )


def test_default_o2_full_piecewise_is_narrowed_and_buckets_clipped(normalize_final):
    ns, mode_cls = normalize_final
    cfg = _cfg(mode_cls.FULL_AND_PIECEWISE, [1, 2, 4, 512, 1024], 1024)
    ns["_normalize_final_compilation"](cfg)
    comp = cfg.compilation_config
    assert comp.cudagraph_mode is mode_cls.FULL_DECODE_ONLY
    assert comp.cudagraph_capture_sizes == [1, 2, 4, 512]
    assert comp.max_cudagraph_capture_size == 512


def test_nested_and_toplevel_equivalent_sizes_clip_identically(normalize_final):
    ns, mode_cls = normalize_final
    nested = _cfg(mode_cls.FULL_AND_PIECEWISE, [4, 8, 512, 1024], 1024)
    merged_cli = _cfg(mode_cls.FULL_DECODE_ONLY, [4, 8, 512, 1024], 1024)
    ns["_normalize_final_compilation"](nested)
    ns["_normalize_final_compilation"](merged_cli)
    for cfg in (nested, merged_cli):
        assert cfg.compilation_config.cudagraph_mode is mode_cls.FULL_DECODE_ONLY
        assert cfg.compilation_config.cudagraph_capture_sizes == [4, 8, 512]
        assert cfg.compilation_config.max_cudagraph_capture_size == 512


def test_all_oversized_buckets_rejected(normalize_final):
    ns, mode_cls = normalize_final
    cfg = _cfg(mode_cls.FULL_DECODE_ONLY, [768, 1024], 1024)
    with pytest.raises(ValueError, match="exceed the decode-side LL capacity 512"):
        ns["_normalize_final_compilation"](cfg)


def test_full_decode_requires_nonempty_buckets(normalize_final):
    ns, mode_cls = normalize_final
    cfg = _cfg(mode_cls.FULL_DECODE_ONLY, [], None)
    with pytest.raises(ValueError, match="requires non-empty cudagraph_capture_sizes"):
        ns["_normalize_final_compilation"](cfg)


def test_explicit_none_and_missing_mode_stay_disabled(normalize_final):
    ns, mode_cls = normalize_final
    explicit_none = _cfg(mode_cls.NONE, [], 0)
    ns["_normalize_final_compilation"](explicit_none)
    assert explicit_none.compilation_config.cudagraph_mode is mode_cls.NONE

    missing = _cfg(None, [1, 2, 4, 512], 512)
    ns["_normalize_final_compilation"](missing)
    assert missing.compilation_config.cudagraph_mode is mode_cls.NONE


def test_final_target_capacity_is_authoritative(normalize_final):
    ns, mode_cls = normalize_final
    cfg = _cfg(mode_cls.FULL_AND_PIECEWISE, [4, 8, 16, 32, 64, 128], 128, sidecar=999)
    cfg.additional_config["hcu"]["deepep_auto_ll_capacity"] = 32
    ns["_normalize_final_compilation"](cfg)
    assert cfg.compilation_config.cudagraph_capture_sizes == [4, 8, 16, 32]
    assert cfg.compilation_config.max_cudagraph_capture_size == 32


def test_capacity_formula_bounds(normalize_final):
    ns, _ = normalize_final
    cfg = _cfg(None, None, None, sidecar=512)
    assert ns["engine_auto_ll_capacity"](cfg) == 512
    # Without a sidecar: min(max_num_seqs*(1+spec), max_num_batched_tokens).
    del cfg.additional_config
    assert ns["auto_ll_capacity_from_config"](cfg) == 512
    cfg.scheduler_config.max_num_seqs = 64
    assert ns["auto_ll_capacity_from_config"](cfg) == 256
    cfg.scheduler_config.max_num_batched_tokens = 100
    assert ns["auto_ll_capacity_from_config"](cfg) == 100
