# Qwen4 W4A8 on gfx936: two optional TP1 decode paths

Both switches are **off by default**. Set them in the worker environment before
starting vLLM and capturing graphs. They are independent: enabling one does not
require enabling the other. Unset the new switch (or set it to `0`) and restart
to roll back that path. Do not toggle a switch on a running engine.

## Target full logits at 84 or 88 rows

Use `VLLM_HCU_SKINNY_LM_HEAD_GFX936_TP1_TARGET_M84_88=1` when the target
regularly verifies 21 or 22 requests with three draft tokens each. Check actual
rows rather than setting the switch based on client concurrency alone.

Keep the AITER skinny path enabled (`VLLM_HCU_SKINNY_LM_HEAD=1` and
`VLLM_HCU_SKINNY_LM_HEAD_AITER=1`), with
`HCU_QWEN4_GFX936_BF16_HEAD_BUCKETS=1` and
`HCU_QWEN4_GFX936_BF16_HEAD_LOCAL_OUT=0`. Only an eligible BF16 target processor
with the installed gfx936 bucket marker and full 248320 x 2048 weight delegates
these two shapes back to the original projection, which selects `local2`.
The draft processor may share that weight but retains its own dispatch.
Token-only selection and other row counts are unchanged.

The two BF16 implementations are not bit-identical. In a replay of 2048
recorded hidden rows regrouped at each width, the maximum absolute logit
difference was 0.0625. Ordered top two IDs, greedy acceptance lengths and emitted
IDs matched in this sample. This is not a guarantee for other prompts or sampling.

## GDN input projection at 16 rows

Use `HCU_QWEN4_GFX936_GDN_MMAC_M16=64` with
`HCU_QWEN4_GFX936_INT8_DENSE=1` and
`HCU_QWEN4_GFX936_INT8_DENSE_NATIVE_EPILOGUE=1`. The value `64` selects the
validated output tile, not a request count. Only the 2048 x 12288 INT8 QKVZ
projection on eligible non-interleaved TP1 GDN layers is considered. Dispatch
checks a pure four-request speculative descriptor with 16 actual rows; missing,
mixed or incompatible metadata falls back. It does not alter the recurrent
kernel, GDN state, cache or acceptance logic. The M16 calculation preserves the
native scale order `(acc * input_scale) * weight_scale`; M1-4 keep their existing
profiles. Graph replay reuses the captured projection, including on padded
batches. Python dispatch counters measure eager calls and captures, not replays.

## Validation scope

- CPU dispatch contracts: `python -m pytest -q tests/unit/test_qwen4_gfx936_tp1.py`.
- On gfx936, Qwen4-35B-A3B W4A8 TP1 with vLLM 0.33, the M16 projection matched
  the native BF16 output on 30 layers of real weights with six synthetic inputs
  per layer in eager and graph replay, and on replays with 1-3 active requests.
- Baseline, target-only and stacked IFB each passed the same first 30 OpenCompass
  HumanEval tasks at pass@1 with greedy decoding and thinking disabled. This
  smoke test is not full-dataset evaluation. A one-token prefill test or a
  decode-only benchmark with synthetic KV cannot establish semantic quality.
- Recheck throughput, request-level mean and p95 time per output token, first
  token latency, acceptance and KV capacity separately for each serving mode.
  Do not add speedups from different batch sizes or serving modes.
