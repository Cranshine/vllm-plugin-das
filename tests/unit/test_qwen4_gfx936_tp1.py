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

        def _apply_head(self, *args):
            return 'bucket'

        def get_top_tokens(self, *args):
            return 'tokens'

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
    ops = NS(skinny_lm_head_gemm=lambda *a: 'skinny')
    api = functions(
        'qwen4_skinny_lm_head.py', 'install_skinny_lm_head', '_use_target_local2',
        '_is_eligible_bf16_lm_head', '_bind_qwen4_processor',
        _select_gemm_variant=lambda m, n: 9, _select_argmax_cfg=lambda m, n: (0, 0),
        _register_custom_ops=lambda *a: None, _install_dp2_draft_lockstep_hooks=lambda: None,
        _load_skinny_lm_head_lib=lambda: (None, None, object()), logger=NS(info=lambda *a: None),
        torch=NS(bfloat16='bf16', Tensor=object, ops=NS(hcu_das_qwen4=ops)),
    )
    w = NS(dtype='bf16', dim=lambda: 2, shape=(248320, 2048), device=0,
           is_contiguous=lambda: True)
    h = NS(weight=w, tp_size=1, _hcu_gfx936_bf16_head_buckets=True, quant_method=object())
    x = NS(dtype='bf16', is_cuda=True, device=0, shape=(84, 2048),
           stride=lambda i: (2048, 1)[i], numel=lambda: 84 * 2048)
    return api, Target, Draft, h, x


HEAD_SWITCH = 'VLLM_HCU_SKINNY_LM_HEAD_GFX936_TP1_TARGET_M84_88'


@pytest.mark.parametrize('opt,local_out', [(None, '0'), ('0', '0'), ('1', '1'), ('1', '0')])
def test_target_only(head, monkeypatch, opt, local_out):
    api, target, draft, h, x = head
    monkeypatch.delenv(HEAD_SWITCH, raising=False)
    if opt is not None:
        monkeypatch.setenv(HEAD_SWITCH, opt)
    monkeypatch.setenv('HCU_QWEN4_GFX936_BF16_HEAD_LOCAL_OUT', local_out)
    api.install_skinny_lm_head()
    t, d = target().logits_processor, draft().logits_processor
    assert t.get_top_tokens.__func__ is d.get_top_tokens.__func__
    for m in (4, 16, 80, 83, 84, 85, 87, 88, 89, 115, 128):
        x.shape = (m, 2048)
        x.numel = lambda: m * 2048
        enabled = opt == '1' and local_out == '0' and m in (84, 88)
        assert t._apply_head(h, x, None) == ('bucket' if enabled else 'skinny')
        assert d._apply_head(h, x, None) == 'skinny'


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
    monkeypatch.setenv(HEAD_SWITCH, '1')
    monkeypatch.setitem(api.install_skinny_lm_head.__globals__, '_load_skinny_lm_head_lib',
                        lambda: (None, None, None))
    api.install_skinny_lm_head()
    for model in (target, draft):
        assert model().logits_processor._apply_head(h, x, None) == 'skinny'


def test_target_rejects_other_vocab_and_dtype_override(head):
    api, target, _, h, x = head
    processor = target().logits_processor
    h.weight.shape = (151936, 2048)
    assert not api._use_target_local2(processor, h, x, None)
    h.weight.shape = (248320, 2048)
    processor.head_dtype = 'float32'
    assert not api._use_target_local2(processor, h, x, None)


@pytest.fixture
def dense(monkeypatch):
    meta = NS(num_prefills=0, num_decodes=0, num_spec_decodes=4,
              num_actual_tokens=16, spec_sequence_masks=object(),
              spec_state_indices_tensor=NS(shape=(4, 4)),
              spec_query_start_loc=NS(shape=(5,)), num_accepted_tokens=NS(shape=(4,)))
    ctx = NS(attn_metadata={'qkvz': meta})
    module(monkeypatch, 'vllm.forward_context', get_forward_context=lambda: ctx,
           is_forward_context_available=lambda: True)
    api = functions(
        'qwen4/low_latency_gfx936_int8_dense.py', '_profile', '_valid_inputs',
        '_full_spec_m16', '_gdn_m16_enabled', 'gdn_mmac',
        torch=NS(Tensor=object, dtype=object, int8='i8', float32='f32', bfloat16='bf16'),
        dense_mm=lambda *a: 'existing', _project=lambda *a: a[-1],
    )
    return api, meta


def run(api, m=16, n=12288, prefix='qkvz', scale_dtype='f32'):
    def tensor(shape, dtype):
        return NS(shape=shape, ndim=2, dtype=dtype, device=0, is_cuda=True,
                  is_contiguous=lambda: True, stride=lambda: (1, shape[0]))

    return api.gdn_mmac(tensor((m, 2048), 'i8'), tensor((2048, n), 'i8'),
                        tensor((m, 1), scale_dtype), tensor((n, 1), 'f32'),
                        'bf16', prefix)


def test_single_opt_in(dense, monkeypatch):
    api, _ = dense
    key = 'HCU_QWEN4_GFX936_GDN_MMAC_M16'
    epi = 'HCU_QWEN4_GFX936_INT8_DENSE_NATIVE_EPILOGUE'
    monkeypatch.setenv(epi, '1')
    monkeypatch.delenv(key, raising=False)
    assert not api._gdn_m16_enabled()
    for value in ('0', '1', '32', '64', 'invalid'):
        monkeypatch.setenv(key, value)
        assert api._gdn_m16_enabled() == (value == '64')
    monkeypatch.setenv(key, '64')
    monkeypatch.setenv(epi, '0')
    assert not api._gdn_m16_enabled()


def test_only_full_shape(dense):
    api, _ = dense
    assert run(api) == ('mmac', 64, 4)
    for rows in (1, 2, 4, 8, 9, 12, 15, 17, 32, 512):
        assert run(api, m=rows) == 'existing'
    assert run(api, n=9216) == 'existing'
    assert run(api, prefix='other') == 'existing'
    assert run(api, scale_dtype='bf16') == 'existing'
    assert api._profile(4, 2048, 12288) == ('mmac', 32, 4)
    assert api._profile(16, 2048, 12288) is None


@pytest.mark.parametrize('field,invalid', [
    ('num_prefills', 1), ('num_decodes', 1), ('num_spec_decodes', 3),
    ('num_actual_tokens', 15), ('spec_sequence_masks', None),
    ('spec_state_indices_tensor', NS(shape=(4, 3))),
    ('num_accepted_tokens', NS(shape=(3,))), ('spec_query_start_loc', NS(shape=(4,))),
])
def test_mixed_padded_or_missing_metadata(dense, field, invalid):
    api, meta = dense
    setattr(meta, field, invalid)
    assert run(api) == 'existing'
    delattr(meta, field)
    assert run(api) == 'existing'


def test_only_supported_gdn_layers(monkeypatch):
    class GDN(NS):
        pass

    class Kernel:
        pass

    module(monkeypatch, 'vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn',
           QwenGatedDeltaNetAttention=GDN)
    api = functions('qwen4/low_latency_gfx936_int8_dense.py', '_enable_gdn_m16',
                    Gfx936DecodeInt8Kernel=Kernel)

    def layer(shape=(12288, 2048), **overrides):
        qkv = NS(scheme=NS(kernel=Kernel()), weight=NS(shape=shape))
        obj = GDN(in_proj_qkvz=qkv, tp_size=1, num_k_heads=16, num_v_heads=32,
                  head_k_dim=128, head_v_dim=128, gqa_interleaved_layout=False,
                  enable_fused_gdn_spec_decode=True, prefix='gdn')
        vars(obj).update(overrides)
        return obj

    accepted = [layer(), layer((2048, 12288), prefix='transposed')]
    rejected = [layer(tp_size=2), layer(num_k_heads=8), layer(num_v_heads=16),
                layer(head_k_dim=64), layer(head_v_dim=64), layer((9216, 2048)),
                layer(gqa_interleaved_layout=True), layer(enable_fused_gdn_spec_decode=False)]
    model = NS(modules=lambda: [*accepted, *rejected, layer(in_proj_qkvz=None), NS()])
    assert api._enable_gdn_m16(model) == len(accepted)
    for obj in accepted:
        assert obj.in_proj_qkvz.scheme.kernel._hcu_gdn_prefix == obj.prefix
    for obj in rejected:
        assert not hasattr(obj.in_proj_qkvz.scheme.kernel, '_hcu_gdn_prefix')
