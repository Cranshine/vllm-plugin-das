# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch contracts; numerical and graph tests require the actual HCU runtime."""
import ast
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
    context.update(os=os)
    exec(compile(tree, str(path), 'exec'), context)
    return NS(**context)


def module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    vars(mod).update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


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
        '_full_spec_m16', 'gdn_mmac',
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
                layer(gqa_interleaved_layout=True), layer(enable_fused_gdn_spec_decode=False),
                layer(prefix=None), layer()]
    del rejected[-1].enable_fused_gdn_spec_decode
    model = NS(modules=lambda: [*accepted, *rejected, layer(in_proj_qkvz=None), NS()])
    assert api._enable_gdn_m16(model) == len(accepted)
    for obj in accepted:
        assert obj.in_proj_qkvz.scheme.kernel._hcu_gdn_prefix == obj.prefix
    for obj in rejected:
        assert not hasattr(obj.in_proj_qkvz.scheme.kernel, '_hcu_gdn_prefix')


def test_other_core_version_keeps_existing_kernel(monkeypatch):
    name = 'vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn'
    module(monkeypatch, name)
    api = functions('qwen4/low_latency_gfx936_int8_dense.py', '_enable_gdn_m16')
    assert api._enable_gdn_m16(None) == 0
