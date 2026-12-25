"""CPU-only tests for the Qwen4 DMTP K / scored-slot layout validation."""

import ast
from pathlib import Path

import pytest


@pytest.fixture
def validate():
    path = (
        Path(__file__).resolve().parents[2]
        / "adapter_extension/src/hcu_vllm_das/qwen4_dmtp.py"
    )
    # qwen4_dmtp.py carries a UTF-8 BOM; let ast.parse decode the source bytes
    # so the fixture works under the local GBK locale as well as UTF-8 mode.
    tree = ast.parse(path.read_bytes(), filename=str(path))
    fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_validate_dmtp_draft_layout"
    )
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    return ns["_validate_dmtp_draft_layout"]


def test_valid_layouts(validate):
    assert validate(2, [1, 2, 3, 4, 5, 6], 3, 1) == (1,)
    assert validate(3, [1, 2, 3, 4, 5, 6], 4, 1) == (1, 2)
    assert validate(7, [1, 2, 3, 4, 5, 6], 8, 1) == (1, 2, 3, 4, 5, 6)


@pytest.mark.parametrize("steps", [0, 1, 8])
def test_rejects_unsupported_k(validate, steps):
    with pytest.raises(ValueError, match="2..7"):
        validate(steps, [1, 2, 3, 4, 5, 6], 9, 1)


@pytest.mark.parametrize("steps, slots", [(3, [1]), (4, [1, 2]), (7, [1, 2, 3, 4, 5])])
def test_rejects_short_scored_slots(validate, steps, slots):
    with pytest.raises(ValueError, match="scored_query_slots"):
        validate(steps, slots, steps + 1, 1)


def test_rejects_out_of_range_scored_slot(validate):
    with pytest.raises(ValueError, match="scored_query_slot"):
        validate(3, [1, 4], 4, 1)


def test_rejects_out_of_range_mtp_slot(validate):
    with pytest.raises(ValueError, match="mtp_t1_input_slot"):
        validate(3, [1, 2], 4, 4)
