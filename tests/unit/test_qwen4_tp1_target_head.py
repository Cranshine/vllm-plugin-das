# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch contracts; numerical and graph tests require the actual HCU runtime."""
import ast
import functools
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest


SRC = Path(__file__).resolve().parents[2] / 'adapter_extension/src/hcu_vllm_das'


def functions(file, *names, **context):
    # As in the scheduler tests, avoid importing torch / registering custom ops
    # at collection time. Execute the real functions, not copied predicates.
    path = SRC / file
    tree = ast.parse(path.read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in names]
    assert {node.name for node in tree.body} == set(names)
    context.update(os=os, functools=functools)
    exec(compile(tree, str(path), 'exec'), context)
    return NS(**context)


def module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    vars(mod).update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


@pytest.fixture
def head(monkeypatch):
    class Processor:
        head_dtype = None
        scale = 1.0
        soft_cap = None
        org_vocab_size = 3
        bucket = ('bucket', 'bucket', 'bucket', 'padding')

        def _apply_head(self, *args):
            return self.bucket

        def _get_logits(self, x, h, bias, skip_gather=False):
            return 'core', self._apply_head(h, x, bias), skip_gather

        def get_top_tokens(self, h, x, bias=None):
            return 'top1', self._apply_head(h, x, bias)

        def get_top_k_tokens(self, h, x, k, bias=None):
            return 'topk', k, self._apply_head(h, x, bias)

    class Logits(tuple):
        def __getitem__(self, idx):
            assert idx[0] is Ellipsis
            return super().__getitem__(idx[1])

    Processor.bucket = Logits(Processor.bucket)

    class Model:
        def __init__(self):
            self.logits_processor = Processor()

    class Target(Model):
        pass

    class Draft(Model):
        pass

    module(monkeypatch, 'vllm', envs=NS(VLLM_BATCH_INVARIANT=False))
    module(monkeypatch, 'vllm.distributed', tensor_model_parallel_all_gather=None)
    layers = 'vllm.model_executor.layers.'
    module(monkeypatch, layers + 'logits_processor', LogitsProcessor=Processor)
    module(monkeypatch, layers + 'vocab_parallel_embedding', UnquantizedEmbeddingMethod=object)
    module(monkeypatch, 'vllm.models.qwen4_exp.amd.model', Qwen4ExpForCausalLM=Target)
    module(monkeypatch, 'vllm.models.qwen4_exp.amd.mtp', Qwen4ExpMTP=Draft)
    monkeypatch.setenv('VLLM_HCU_SKINNY_LM_HEAD', '1')
    monkeypatch.setenv('HCU_QWEN4_GFX936_BF16_HEAD_LOCAL_OUT', '0')
    ops = NS(skinny_lm_head_gemm=lambda *a: 'skinny',
             skinny_lm_head_argmax=lambda *a: (None, 'fused'))
    api = functions(
        'qwen4_skinny_lm_head.py', 'install_skinny_lm_head', '_use_target_local2',
        '_is_eligible_bf16_lm_head', '_bind_qwen4_processor',
        _select_gemm_variant=lambda m, n: 9, _select_argmax_cfg=lambda m, n: (0, 0),
        _DP2_LM_HEAD_COMM=None,
        _register_custom_ops=lambda *a: None, _install_dp2_draft_lockstep_hooks=lambda: None,
        _load_skinny_lm_head_lib=lambda: (None, None, object()), logger=NS(info=lambda *a: None),
        torch=NS(bfloat16='bf16', Tensor=object, ops=NS(hcu_das_qwen4=ops)),
    )
    w = NS(dtype='bf16', dim=lambda: 2, shape=(248320, 2048), device=0,
           is_contiguous=lambda: True)
    h = NS(weight=w, tp_size=1, _hcu_gfx936_bf16_head_buckets=True, quant_method=object(),
           shard_indices=NS(num_org_vocab_padding=0, org_vocab_start_index=0))
    x = NS(dtype='bf16', is_cuda=True, device=0, shape=(84, 2048),
           stride=lambda i: (2048, 1)[i], numel=lambda: 84 * 2048)
    return api, Target, Draft, h, x


@pytest.mark.parametrize('local_out', [None, '0', '1'])
def test_target_only(head, monkeypatch, local_out):
    api, target, draft, h, x = head
    if local_out is None:
        monkeypatch.delenv('HCU_QWEN4_GFX936_BF16_HEAD_LOCAL_OUT', raising=False)
    else:
        monkeypatch.setenv('HCU_QWEN4_GFX936_BF16_HEAD_LOCAL_OUT', local_out)
    api.install_skinny_lm_head()
    t, d = target().logits_processor, draft().logits_processor
    assert t.get_top_tokens.__func__ is d.get_top_tokens.__func__
    for m in (4, 16, 80, 83, 84, 85, 87, 88, 89, 115, 128):
        x.shape = (m, 2048)
        x.numel = lambda: m * 2048
        enabled = local_out in (None, '0') and m in (84, 88)
        for skip in (False, True):
            baseline = ('core', 'skinny', skip)
            expected = t.bucket if skip else ('bucket',) * 3
            assert t._get_logits(x, h, None, skip) == (expected if enabled else baseline)
            assert d._get_logits(x, h, None, skip) == baseline


@pytest.mark.parametrize('m', [84, 88])
def test_token_only_keeps_baseline_on_shared_head(head, monkeypatch, m):
    api, target, draft, h, x = head
    api.install_skinny_lm_head()
    x.shape, x.numel = (m, 2048), lambda: m * 2048
    t, d = target().logits_processor, draft().logits_processor
    for processor in (t, d):
        assert processor.get_top_tokens(h, x) == ('top1', 'skinny')
        assert processor.get_top_k_tokens(h, x, 2) == ('topk', 2, 'skinny')
    monkeypatch.setitem(api.install_skinny_lm_head.__globals__, '_select_argmax_cfg',
                        lambda m, n: (1, 1))
    for processor in (t, d):
        assert processor.get_top_tokens(h, x) == 'fused'
        processor.scale = 2.0
        assert processor.get_top_tokens(h, x) == ('top1', 'skinny')
    t.bucket = None
    assert t._get_logits(x, h, None) is None


@pytest.mark.parametrize('field,value', [
    ('tp_size', 2), ('_hcu_gfx936_bf16_head_buckets', False),
    ('quant_method', None), ('device', 1), ('stride', lambda i: (1, 84)[i]),
    ('is_cuda', False), ('dtype', 'fp16'), ('shape', (1, 84, 2048)),
])
def test_target_rejects(head, field, value):
    api, target, _, h, x = head
    p = target().logits_processor
    assert api._use_target_local2(p, h, x, None)
    assert not api._use_target_local2(p, h, x, object())
    setattr(h if hasattr(h, field) else x, field, value)
    assert not api._use_target_local2(p, h, x, None)


def test_target_needs_aiter(head, monkeypatch):
    api, target, draft, h, x = head
    monkeypatch.setitem(api.install_skinny_lm_head.__globals__, '_load_skinny_lm_head_lib',
                        lambda: (None, None, None))
    api.install_skinny_lm_head()
    for model in (target, draft):
        assert model().logits_processor._get_logits(x, h, None) == ('core', 'skinny', False)


def test_target_rejects_other_vocab_and_dtype_override(head):
    api, target, _, h, x = head
    processor = target().logits_processor
    h.weight.shape = (151936, 2048)
    assert not api._use_target_local2(processor, h, x, None)
    h.weight.shape = (248320, 2048)
    processor.head_dtype = 'float32'
    assert not api._use_target_local2(processor, h, x, None)
