# glm-vx's decode kernels against SGLang 0.5.22's, on one H200 (2026-12-11)

Which of glm-vx's kernels might be worth contributing to SGLang or vLLM? This folder runs the GPU work of a GLM-5.3
decode step at one TP8 rank twice on the same inputs: once with glm-vx's kernels and once with SGLang 0.5.22's own
code (installed from PyPI). It times both the same way and checks both against a float64 reference, for
M = 1, 2, 4, 8 and 16 tokens.

## Result

At one token (M = 1), glm-vx's kernels take 0.59–0.77× SGLang's time, and their outputs are about 100× (MoE) to
100,000× (dense) closer to the float64 reference: no activation quantization. From M = 2 to 4 SGLang's kernels catch up, and past that
they win, by up to 4.5×.

Times are in µs for one call: an L2 read flush, then a CUDA graph replay timed by events, median of 5 rounds of 50.
Error is the RMS error over the RMS of the float64 reference.

| Op (one TP8 rank of GLM-5.3) | glm-vx | SGLang 0.5.22 (H200 default path) | glm-vx / SGLang | Error, glm-vx | Error, SGLang |
|---|---|---|---|---|---|
| MoE: 8 routed experts + the shared one | **21.63** (plain-Vx down), 23.94 (served down) | 33.15 (Triton `fused_moe`) | **0.65** (0.72) | 2.2e-4 | 5.0e-2 |
| q_a + kv_a, 2624 × 6144 | **12.06** | 15.63 (quant + DeepGEMM) | **0.77** | 1.4e-7 | 2.7e-2 |
| q_b, 2048 × 2048 | **6.69** | 11.30 | **0.59** | 9.9e-8 | 2.7e-2 |
| indexer wq_b, 4096 × 2048 | **7.20** | 11.86 | **0.61** | 9.8e-8 | 2.6e-2 |
| o_proj, 6144 × 2048 | **7.84** | 12.75 | **0.61** | 9.6e-8 | 2.6e-2 |

glm-vx's best time over SGLang's best time, by token count (below 1: glm-vx faster):

| Op | M = 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| MoE | **0.65** | 1.05 | 1.41 | 1.76 | 2.23 |
| q_a + kv_a | **0.77** | **0.81** | 1.23 | 2.33 | 4.45 |
| q_b | **0.59** | **0.71** | **0.85** | 1.58 | 2.83 |
| wq_b | **0.61** | **0.72** | **0.89** | 1.55 | 2.86 |
| o_proj | **0.61** | **0.95** | 1.18 | 2.13 | 3.82 |

`runs/read-flush/table.md` has every implementation at every M, and the errors.

Above M = 1, the glm-vx side is its decode kernels run M times (MoE) or in slabs of 4 tokens (dense). That is what
glm-vx serves for the dense Linears of a 4-token MTP verify step, but not for its MoE (grouped by expert) or for
batched decode (cuBLASLt and a grouped GEMM). Those served paths were not measured here; issue #101 tracks them.

**The precision difference is by design.** SGLang quantizes each token to e4m3 (3 mantissa bits) in groups of 128
before each block-FP8 GEMM: once on the dense layers, twice in the MoE (before gate/up and before down). That gives
2.6% RMS error on the dense layers and about 4.5% on the MoE. glm-vx keeps the activations in f32 (dense) or f16 (MoE
down) and converts the FP8 weights in registers.

### Where the time goes at M = 1

From nsys traces of the timed loop: each op's kernels in one graph replay, median of 10 replays
(`runs/read-flush/timeline-*.txt`). SGLang's kernels use programmatic dependent launch: a kernel may start before
the one before it ends and wait for it. So the start times below are what count.

**MoE.** SGLang's replay spans 30.1 µs:

| Step | Kernel | Time (µs) |
|---|---|---|
| Align | `moe_align` | 1.6 |
| Quantize | `per_token_group_quant` | 1.5 |
| Gate/up GEMM | `fused_moe_kernel` | 16.8 |
| SwiGLU | `act_and_mul` | ends about 0.9 later |
| Quantize | `per_token_group_quant` | 1.7 |
| Down GEMM (Triton, TMA) | `fused_moe_kernel` | 6.3 |
| Sum | `moe_sum_reduce` | ends about 1.8 later |

glm-vx's replay spans 19.2 µs: `fp8_moe_cvt_gate_up` (gate/up with SwiGLU fused, 11.8 µs), then
`fp8_moe_vxmm16_down_at` (7.2 µs; the served `fp8_moe_mma16_down_at` takes 9.4 µs). The gain has two sources:

- **The gate/up kernel:** 11.8 against 17.6 µs, from the start of SGLang's gate/up GEMM to the end of its SwiGLU.
- **SGLang's align, two quantize and sum kernels:** about 7 µs of its 30.1, the time outside its three main kernels.

**SGLang's down GEMM is faster than either of glm-vx's down kernels**: 6.3 against 7.2 and 9.4 µs.

**Dense.** SGLang runs a 1.2–1.4 µs quantize kernel, then DeepGEMM's `sm90_fp8_gemm_1d2d_impl`, starting about
0.25 µs after it. The DeepGEMM kernel alone already takes longer than glm-vx's whole kernel:

| Op | DeepGEMM GEMM alone (µs) | glm-vx kernel (µs) |
|---|---|---|
| q_a + kv_a | 10.34 | 9.71 |
| q_b | 6.80 | 4.21 |
| wq_b | 7.17 | 4.78 |
| o_proj | 8.16 | 5.44 |

### What it could save SGLang per token at batch 1

The sum of the M = 1 differences over GLM-5.3's layers:

| Op | Saving a call (µs) | Calls a token | Saving a token (ms) |
|---|---|---|---|
| MoE | 11.5 (9.2 with the served down kernel) | 75 MoE layers | 0.86 (0.69) |
| q_a + kv_a, q_b, o_proj | 13.1 | 78 layers | 1.02 |
| wq_b | 4.7 | 21 layers with their own indexer | 0.10 |
| **All** | | | **1.8–2.0** |

That is about 20% of SGLang's 9.18 ms per token at batch 1 (`nvidia-social/report.md`, 1k context, no speculative
decoding). This is an estimate from kernels timed alone with a cold L2, not a measurement inside SGLang.

## What this says about contributing kernels upstream

- **The block-FP8 matrix-vector kernel for 1–2 tokens is the clearest candidate.**
  - It takes 0.59–0.77× the time of quantize + DeepGEMM at M = 1 and 0.71–0.95× at M = 2.
  - It needs no quantize kernel, and it is exact to f32 rounding.
  - It is small and self-contained. In SGLang it would be an M ≤ 2 branch in the block-FP8 linear dispatch
    (`deepgemm_w8a8_block_fp8_linear_with_fallback` in `fp8_utils.py`); vLLM's block-FP8 linear would take it the same
    way.
- **The MoE path helps only at M = 1.** At M = 2 it is level, and from M = 4 SGLang's expert-grouped Triton kernel wins
  1.4–2.2×. glm-vx runs the experts a token at a time, so each extra token reads the experts' weights again. The parts
  worth taking:
  - the gate/up kernel (SwiGLU fused, FP8 weights × f16/f32 activations);
  - skipping the align, quantize and sum kernels at M = 1.

  SGLang's own down GEMM would stay, since it is faster than glm-vx's.
- **Speculative decoding gets little from either.** With MTP, SGLang reaches 2.2–3.9 ms per token. Its verify pass runs
  about 4 tokens through every layer, where these kernels are slower (MoE 1.41×, q_a + kv_a 1.23×, o_proj 1.18× at
  M = 4). Only the draft layer's single-token steps would use the M = 1 path.
- **Both proposals change SGLang's numerics, in the more precise direction** (w8a16 against w8a8). Maintainers will
  want accuracy evaluations, but no accuracy is given up.
- **Upstream takes CUDA or Triton, not Vx.** These are vxc-built PTX kernels. A port has to be timed again in this
  harness (`sglang_side.py` would call it the same way).

### What it says about glm-vx

It does not yet explain why glm-vx's MTP does not pay off (100.5 against 112.5 tok/s/user, `nvidia-social/report.md`).
The served 4-token verify step runs the experts grouped by expert (`many_moe='grouped'`: `fp8_gemm_grouped_m64` on e4m3
inputs, as SGLang's), which was not measured here. The per-token path measured here (`many_moe='rows'`, opt-in with
`--mtp-moe rows`) costs 1.41–1.67× SGLang's kernel at M = 4 (77.4 with the plain-Vx down kernel and 91.9 with the
default one, against 54.9 µs). The verify step does use the dense `_m4` kernels measured here, and they are behind
DeepGEMM for q_a + kv_a (1.23×) and o_proj (1.18×) at M = 4. Issue #101 tracks timing the served paths and closing
these gaps.

## Setup

What both sides share:

| | |
|---|---|
| GPU | one NVIDIA H200 (Nebius gpu-h200-sxm, 1gpu-16vcpu-200gb), driver 580.196.07 (`runs/nvidia-smi.txt`) |
| inputs | `cases.py make`, seed 1, written once and read by both sides; see below |
| reference | `cases.py ref`: float64 sums of the dequantized weights and the bf16-valued tokens |
| timing | each op captured in one CUDA graph; a timed run is an L2 flush, an event, the replay, an event; the median of 50 runs a round, 5 rounds, the op order reversed every other round, the median round reported |
| read flush (main tables) | a kernel reading 256 MB (glm-vx: a matvec over zero codes; SGLang: `torch.sum`): L2 holds clean, unrelated lines, as after a decode step's earlier weight reads |
| copy flush (`runs/copy-flush/`) | a 512 MB copy: L2 holds dirty lines that the timed kernels then share DRAM bandwidth with while they are written back. It adds 0.5–5.4 µs to both sides; the ratios at M = 1 are 0.62–0.87 (MoE 0.69) and the crossovers are the same |

The inputs (`cases.py make`):

- **Weights:** e4m3 codes nearest to N(0, 110) draws, so a block's largest value reaches about 448; block scales
  U(1.5e-4, 2.5e-4).
- **Tokens:** N(0, 1), rounded to bf16 values.
- **Routing:** 8 distinct routed experts a token plus the shared one, with weights summing to 2.5 (GLM-5.3's
  `routed_scaling_factor`) and 1.0 for the shared expert.

What differs:

| | glm-vx (`ours.py`) | SGLang (`sglang_side.py`) |
|---|---|---|
| MoE | `fp8_moe_cvt_gate_up` then `fp8_moe_mma16_down_at` (served) or `fp8_moe_vxmm16_down_at` (`--moe-mma vx16`), a token at a time as the decode step's `experts_on` | `fused_moe` (`moe_runner/triton_utils/fused_moe.py`), E = 257 with the shared expert fused, `routed_scaling_factor` 2.5; the H200 configs of triton_3_5_1 (SGLang's fallback from Triton 3.8.0, with the warning it prints); routing given, not timed |
| dense | `fp8_matvec_cvt_tiles3` (q_a + kv_a in one launch) and `fp8_matvec_cvt_tiles` at M = 1; their `_m4` kernels a slab of up to 4 tokens above that (the MTP verify step's) | `deepgemm_w8a8_block_fp8_linear_with_fallback` (what `Fp8LinearMethod` uses on H200: `sglang_per_token_group_quant_fp8` then DeepGEMM `fp8_gemm_nt`), and `triton_w8a8_block_fp8_linear` |
| activations | f32 in, FP8 weights converted to f16 in registers; the MoE down step's activations in f16 | bf16 in, quantized to e4m3 a group of 128 |
| software | PTX built by vxc of Vx 8b955de6e from glm-vx main 9f2a8b7 (the kernels are unchanged on main since), loaded by `gpu/runtime.py` | SGLang 0.5.22, torch 2.14.1+cu130, Triton 3.8.0, sgl-deep-gemm 0.2.2, sglang-kernel 0.4.9, flashinfer 0.7.1, CUDA 13.0 (`runs/sgl-versions.txt`) |

SGLang's global state is set up as its own `benchmark/kernels/fused_moe_triton` scripts do it: `ServerArgs` (with
GLM-5.3's config.json), a one-rank process group and model parallel. DeepGEMM's JIT warmup runs before timing. SGLang
has no tuned Triton block-FP8 GEMM configs for these shapes and says so; that path is not its H200 default.

**Noise:**

- Every glm-vx op's 5 rounds lie within 2.6% of each other; the median spread is 0.4%.
- SGLang's median spread is 1.2%.
- One exception: SGLang's q_a + kv_a through DeepGEMM at M = 1–4 alternates between about 15.5 and 17.6 µs with the op
  order. The median reported is the lower value, the one that favours SGLang.

The events time 2.6–3.9 µs more than the kernels' span (the graph launch), on both sides alike. That narrows the
ratios but not the differences.

## Files

| File | What it is |
|---|---|
| `cases.py` | shapes, inputs (`make`) and the float64 reference (`ref`) |
| `ours.py` | glm-vx's side (`--flush read` or `copy`, `--ms`, `--only`) |
| `sglang_side.py` | SGLang's side, same options |
| `compare.py` | the tables with errors, from one run folder |
| `timeline.py` | each op's kernels a replay, from an nsys sqlite export |
| `job.sh` | the whole run on a fresh 1x H200 in one script |
| `runs/read-flush/` | main run: `ours.json`, `sglang.json` (every round), logs, `table.md`, `timeline-{ours,sglang}-M{1,4}.txt` |
| `runs/copy-flush/` | the same with the copy flush |
| `runs/box/` | the three rounds as they ran (`jsgb.sh`; `jsgb2.sh` after adding python3.12-dev and ninja on PATH, which SGLang's JIT kernels need; `jsgb3.sh` for the timelines) and the box's log |

To run it again: put `repo.tar.gz` (`git archive HEAD`) and `build-spawn.tar.gz` (a build's `gpu/build/spawn`) in
`~/sgb` on a 1x H200 and run `bash job.sh`. It takes about 15 minutes, mostly SGLang's install and DeepGEMM's JIT
warmup.

## Limits

- **Kernels alone, one rank, one GPU, a cold L2.** Not a served token, not inside SGLang's model code (which may fuse
  or overlap more, for example with its two-stream overlap), not tensor parallelism on 8 GPUs.
- **Random weights and tokens, one seed.** Neither side has data-dependent paths, but the errors depend on the
  distributions.
- **glm-vx's MoE above M = 1 is the per-token path only.** The MoE it serves above one token was not measured: the MTP
  verify step's `fp8_gemm_grouped_m64` path and batched decode's `fp8_gemm_grouped_loop_m64`. Nor were batched decode's
  dense Linears (cuBLASLt block FP8), so the M = 8 and 16 dense rows compare SGLang with kernels glm-vx does not serve
  there.
- **Router and top-k are not included on either side.** glm-vx fuses them into one kernel (`router_bf16`); SGLang runs
  a gate GEMM and a top-k kernel.
- **One machine, one day.** SGLang releases after 0.5.22 may change any of this.
