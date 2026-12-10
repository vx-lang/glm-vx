What makes us faster than SGLang at batch 1. Mostly specialization. SGLang uses general GEMM and attention libraries tuned for large batches. Our kernels are written for one token per step. From each engine's kernel profile of one decode step at a 1000-token context (z5):

┌────────────────┬───────────────────────────────────────────────┬─────────────────────────────────────────────────────┐
│  Part of the   │                    SGLang                     │                       glm-vx                        │
│      step      │                                               │                                                     │
├────────────────┼───────────────────────────────────────────────┼─────────────────────────────────────────────────────┤
│ MoE experts    │ ~4 ms: a generic Triton MoE GEMM (2 per       │ 2 kernels per layer: SwiGLU fused into gate/up, the │
│ (the biggest   │ layer), a separate SwiGLU kernel, a separate  │  weighted sum fused into down, the FP8 weights      │
│ cost)          │ sum-reduce kernel, plus FP8 quantization of   │ converted to f16 in registers so activations are    │
│                │ the activations before each GEMM              │ never quantized; down now on tensor cores (moe_mma) │
├────────────────┼───────────────────────────────────────────────┼─────────────────────────────────────────────────────┤
│                │ DeepGEMM: tensor-core tiles of 64+ rows for a │ Matrix-vector kernels that stream each weight once  │
│ Dense FP8      │  single row, mostly wasted, plus a            │ at near memory bandwidth, activations kept in f32   │
│ layers         │ quantization pass before each (~0.9 ms of     │ (also more precise)                                 │
│                │ quantize kernels per step)                    │                                                     │
├────────────────┼───────────────────────────────────────────────┼─────────────────────────────────────────────────────┤
│ Attention      │ FlashAttention-3 plus combine and prepare     │ A single-query MLA decode kernel (mla_tc_at), ~0.65 │
│                │ kernels, ~1.5 ms                              │  ms                                                 │
├────────────────┼───────────────────────────────────────────────┼─────────────────────────────────────────────────────┤
│                │                                               │ 1,521 kernels, the whole step in one CUDA graph,    │
│ Launches       │ 2,280 kernels per step                        │ glue fused (norm pairs, router and top-k in one     │
│                │                                               │ launch, cache-row writes)                           │
├────────────────┼───────────────────────────────────────────────┼─────────────────────────────────────────────────────┤
│ All-reduce     │ Fused all-reduce + norm, ~8.6 µs              │ One-shot over NVLink, 5.1 µs, plus norm 2.9 µs:     │
│                │                                               │ about even                                          │
├────────────────┼───────────────────────────────────────────────┼─────────────────────────────────────────────────────┤
│ Host           │ Schedules the next step while the GPU runs    │ Same now: the decode loop runs on the GPU           │
│                │                                               │ (device_decode)                                     │
└────────────────┴───────────────────────────────────────────────┴─────────────────────────────────────────────────────┘

So the lead comes from not paying for batch machinery at batch 1: no tile padding, no activation-quantization passes, no separate activation and reduction kernels. The other side of that: SGLang is built for throughput at large batch sizes, and at batch 8–64 its GEMMs would use their tiles properly. Our 7% lead is specific to batch 1, which is our goal.

