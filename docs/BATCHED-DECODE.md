# Batched decode: more than one sequence a step (#82)

**Status (2026-12-15): built.** `glm-vx-serve --batch N` (PR #99, main f4e9b6d) decodes up to N sequences in one
step. On 8x H200 on 10 Dec it gave 315.3 tok/s/GPU at 18.6 tok/s/user with 16 requests in flight, and GSM8K 0.915
([README](../README.md#numbers)). The gap to SGLang under load is tracked in #101 (scenario C).

The rest of this page is the plan as written on 2026-12-02, when glm-vx-serve decoded one sequence at a time
(`"max_sequences": 1`). It came from reading the code at main cabed44 and the branches `vx-mla-tc` (#81) and
`mtp-verify` (#63, item 8). Its estimates are estimates; nothing in it is measured unless it says so.

## Why

SemiAnalysis InferenceX ranks engines by tokens/s per GPU against interactivity (tokens/s per user), over a
concurrency sweep. Its H200 sweep is 8k in / 1k out at concurrency 4 to 64. #80 has the method and our baseline,
measured on 8x H200 with InferenceX's client on 2026-12-02:

| 8k in / 1k out | tok/s/GPU | tok/s/user (median) | TTFT median |
|---|---|---|---|
| glm-vx, concurrency 1 | 58.5 | 112.5 | 9.4 s |
| glm-vx, concurrency 4 | 58.9 | 112.6 | 61.7 s |
| SGLang FP8, GLM-5, InferenceX's page | 788 / 572 / 395 | 30 / 50 / 75 | |

At concurrency 4 the only thing that grows is queueing. Throughput stays at one request's.

## The rule: the same numerics as SGLang

The maintainer's decision: batched decode is numerically the same as SGLang's.
- Activations are quantized to e4m3 per 128 columns before the block-FP8 GEMMs, as SGLang's w8a8 block-FP8 decode
  does.
- A request's bits may depend on what it is batched with, as they do in SGLang.
- Batch-invariant kernels (each row's arithmetic in its batch-1 order) are out of scope.
- Precision never goes below SGLang's recipe: no FP4, and nothing below its FP8.

One invariant stays: for the same schedule, the Vx host is bit-identical to the Python reference engine. So the CPU
checks (`record_launches.py` against `glm_decode --dry-run`, `check_decode.py --static`, `tests/test_vx_engine.py`)
keep working.

## What the batch's rows reuse from prefill

A decode step over B sequences is one row a sequence. Most of a layer is the same as a prefill chunk of B rows
(`host/glm_decode/prefill.vx`):

| part of the step | prefill code it reuses |
|---|---|
| FP8 Linears: q_a, kv_a, q_b, the indexer's wq_b, o_proj, the dense MLP | `lt_linear`: `fp8_quant_groups` at M = `bucket(B)`, then cuBLASLt's block-FP8 matmul |
| the router; the indexer's `weights_proj`; lm_head | `route` (`lt_bf16`, `router_topk_rows`); `lt_bf16` |
| the experts | `moe`: `moe_group_*`, then fp8_gemm's grouped GEMM. It stays on the device, so a graph can capture it after a warm pass |
| norms | `rmsnorm_rows`, `residual_rmsnorm` |
| the MLA absorbs (W_UK^T, W_UV) | `vx-mla-tc`'s `lt_bf16_strided` and the bf16 absorbs, as flashmla_sparse keeps them |

## What must be new

- **Attention, a sequence a row.** SGLang on sm_90 decodes with `fa3` over a bf16 KV cache, sparse over each row's
  top-k (benchmarks/SGLANG-SETUP.md).
  - `mtp-verify` has `mla_q_rope_bf16_rows_at`, `mla_tc_rows_at` and `mla_flash_merge_rows_at` for the rows of one
    sequence. They need each row's cache `base` added to their gather ids.
  - `mla_prefill_sparse_tc` does not fit: it assumes consecutive positions and runs one block a query.
- **The indexer, a sequence a row.**
  - The queries, weights and RoPE reuse `lt_linear`, `lt_bf16` and `iq_rows_prefill`.
  - The scores need a rows variant of `index_scores_mma_hist_at`: a 2-D grid of (row, 128 keys), keys from the row's
    `base`, a histogram a row. `index_scores_chunk_at` scores one sequence's keys for many queries.
  - `topk_select_rows` must read each row's key count instead of `start + row + 1`.
  - SGLang scores in FP8 with an FP8 key cache. Ours scores bf16 queries against f32 keys, which is not below it.
    FP8 keys would be allowed and would save about 8% of the cache.
- **Cache writes at each row's position.** Today's writers (`kv_rows_prefill_bf16`, `index_key_rows`, mtp-verify's
  `kv_cache_rows_at`) write consecutive positions of one sequence, which is what lets Vx's race proof accept them.
  The new writers need one block that loops over the rows, or fixed slots with a launch a slot.
- **Step inputs a row:** `[position, tokens, count, splits, base]`. `step_rows` assumes consecutive positions.
- **Cross-rank sums:** the one-shot `tp_all_reduce` over B x hidden. Prefill's NCCL sum costs about 20 us x 156 a
  step. The PeerSum in `join` is sized for the largest B.
- **Sampling:**
  - greedy rows: `argmax_pair` a row, then one all_gather;
  - sampled rows: their lm_head rows gathered and drawn on the host (`sample.vx`).

  Steps are synchronous until the device-side step-ahead (M5).
- **Graphs:** one for each `bucket(B)` in {4, 8, 16, 32, 64}, which is cuBLASLt's M. Each is warmed eagerly, then
  captured. A request's bits depend mainly on its bucket, since cuBLASLt picks its algorithm by M.
- **Scheduler and followers.**
  - `glm_serve/sched.vx` keeps N active requests in slots, and interleaves decode turns with prefill chunks.
  - New follower commands:
    - `N slot base rows` / `X slot`: a sequence takes or frees a range of the cache pool;
    - `C slot 0 tokens`: a prefill chunk into a slot;
    - `B (slot token)xn`: one batch step;
    - later, the batch changes and the step-ahead.

    Rank 0's command log is the schedule.
- **The Python reference:**
  - `ResidentGLM.decode_rows` and slots;
  - a batched turn in `glm_vx/scheduler.py`;
  - Lockstep and `follower_main`'s commands;
  - slots in the CPU test model;
  - lifting `server.py`'s one-sequence limit.

No new trusted code is expected: gpu_sys already has the strided matmul (`vx-mla-tc`), graphs, NCCL and peer memory.

## Memory

Every TP rank holds the whole MLA cache: the heads split, the latent does not. A token costs 100,608 bytes a rank:
- latents, 78 x 512 x 2 = 79,872;
- RoPE keys, 78 x 64 x 2 = 9,984;
- the indexer's f32 keys, 21 full-indexer layers x 128 x 4 = 10,752.

About 40 GB of a 141 GB H200 is left for the pool next to about 96 GB of weights, prefill's scratch and CUDA's own:

| context | a sequence | most sequences |
|---|---|---|
| 8,192 | 0.82 GB | about 43 |
| 32,768 | 3.30 GB | about 11 |
| 65,536 | 6.59 GB | 6 |

At 8k/1k the MoE's time limits B before memory does. At 64k memory caps it at 6. SGLang's DP attention, a different
design, is what avoids the replicated cache.

## Milestones

| # | What | Check | Effort |
|---|---|---|---|
| M0 | GPU spike, not merged. `glm_decode --batch S`: S fixed slots (cache views offset a slot), prompts prefilled a slot at a time, and the step as prefill's layer loop over S rows with today's B=1 attention and indexer kernels launched once a slot. The host picks the tokens and uploads the next inputs. | `ranks.sh 8 --time` at 8k for S = 1, 4, 8, 16; 32 greedy tokens against B=1 | 2 d |
| M1 | Python: `decode_rows`; the rows attention, indexer and cache-writer kernels; buckets; slots in Scheduler, Lockstep and the CPU test model | On the emulator: each non-GEMM rows kernel equals its B=1 kernel row by row, bit for bit; `decode_rows` within tolerance of `forward()`; 2 emulated ranks | 7-9 d |
| M2 | glm_decode's `decode_rows` | `record_launches.py --batch SCHED` against `--dry-run`: `check_decode --static` over every launch, cuBLASLt call, tensor map and upload | 5 d |
| M3 | glm_serve: the scheduler, the commands, `/health` | `test_vx_engine.py`: frames and command logs equal Python's | 4-6 d |
| M4 | GPU | Logits bit-identical to Python's for a schedule; GSM8K; InferenceX 8k/1k at concurrency 4-16 | 3 node-days |
| M5 | Speed: the device step-ahead, one-shot sums, a small-M grouped MoE, (B, context) graph keys | as M1 and M2 | about 2 weeks |
| M6 | A paged pool (#85), FP8 index keys, device sampling | | later |

#81 (`mla_tc` prefill) comes first. Prefill at today's 780 tokens/s caps 8k/1k near 110 tok/s/GPU however many
sequences decode together.

## What to expect (estimates)

- **The step.** Today's attention and indexer kernels cost about 1.9 ms a slot a step. The MoE reads about 33 / 57 /
  103 distinct experts at S = 4 / 8 / 16, about 4.7 MB each a rank. So M0's step is about 20 / 30 / 50 ms, which is
  about 200 / 270 / 320 output tok/s for the batch, against 112 today. M1's rows kernels remove most of the per-slot
  cost, which should bring S = 8 to about 21 ms.
- **InferenceX 8k/1k.** A request costs prefill + 1024 t(S) / S of GPU time, and throughput is 9,216 tokens / that /
  8 GPUs:
  - with today's 9.4 s prefill: about 85-100 tok/s/GPU at concurrency 4-16;
  - with #81's prefill at an estimated 1.5 s: about 200-300 tok/s/GPU, at roughly 20-45 tok/s/user once prefill
    stalls are counted.

  SGLang's point is 572 at 50.

## Correctness checks

1. **Vx equals Python for a schedule, bit for bit.**
   - CPU: `record_launches.py --batch` against `glm_decode --dry-run --batch` on a scripted schedule, through
     `check_decode --static`; `test_vx_engine.py`'s command logs.
   - GPU: `reference.py --batch` against `glm_decode --batch` on the proxy at 1 and 8 ranks.
   - GLM-5.3: glm-vx-serve's rank-0 command log replayed through Python's follower, logits compared.
2. **GSM8K 200 at concurrency 16 within noise of batch 1.** For scale, SGLang's two runs scored 0.915 and 0.935
   and differed on 14 questions; glm-vx has scored 0.920-0.940. Report the gap and the questions that differ.
3. **B=1 through the batched path differs from today's decode.**
   - Why: every FP8 Linear and expert gets e4m3 inputs where today's get f32 (or f16 with a power-of-two scale in
     the experts' down). The router, `weights_proj` and lm_head get bf16 inputs instead of f32. The absorbs are
     bf16 instead of FP8 with f32.
   - The recipe is the one prefill already runs. It is "close, not equal" to `forward()`; with it, z63 scored GSM8K
     0.940 and kept z5's 32 greedy tokens.
   - On one GPU, measure: each layer's relative error against the f32 path, the largest logit difference over the
     largest logit, top-1 agreement, and the first token that diverges. The same between buckets 4 and 16.

## Risks and open questions

- **The indexer's `wk` in prefill is below SGLang today.** `prefill.vx` runs `wk` through `lt_linear`, which
  quantizes its input to e4m3. SGLang dequantizes `wk` at load and fuses it with `weights_proj` in one BF16 GEMM
  (benchmarks/SGLANG-SETUP.md). Under "never below SGLang" it should be a BF16 GEMM, in prefill now and in the
  batched step.
- **The grouped GEMM at one row an expert.** It uses 64-row tiles, so its efficiency at about one row an expert is
  unknown. SGLang runs Triton's fused MoE there.
- **Graph capture.** cuBLASLt and the grouped GEMM have not been captured in a graph before.
- **The race proof** for the per-row cache writers.
- **Prefill dominates 8k/1k** until #81 lands.
