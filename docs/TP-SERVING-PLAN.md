# Closing the gap to SGLang `--tp 8` at batch 1 (#34, #63), 2026-11-18

This is a plan. A number is a measurement only when an evidence directory is named next to it. Everything
marked "expected" is an estimate from z5's profile. Precision rule: FP8 is allowed where SGLang uses FP8, and
nothing goes below SGLang (no FP4).

## Where we stand (updated 2026-11-20)

GLM-5.3 (block FP8) on the Nebius 8x H200, batch 1.
- **Client.** Both engines are measured with SGLang 0.5.22's `sglang.benchmark.serving` at concurrency 1. SGLang is
  measured on its native endpoint; glm-vx is measured on `/v1/completions` (`--backend vllm`). SGLang through
  `/v1/completions` gives the same W1 TPOT (z6).
- **Workloads.** W1 and W3 use the commands in `benchmarks/SGLANG-SETUP.md`: the `random` dataset at fixed
  lengths, seed 42. ShareGPT uses `--dataset-name sharegpt --num-prompts 50`.
- **glm-vx options.** `device_decode`, `moe_mma`, `fuse_mla_q`, `moe_down2`, `fuse_router`, chunked prefill and
  `topk_bitmap`.

| workload | SGLang `--tp 8` (z6) | glm-vx `--tp 8` | glm-vx / SGLang |
|---|---|---|---|
| W1 1000/1000: TPOT median | 9.18 ms | 8.55 ms (z35; z27d the same) | 0.93 |
| W1: TTFT median | 88.7 ms | 624 ms (z35) | 7.0 |
| W1: E2E median | ~9260 ms (computed: 88.7 + 999 x 9.18) | 9165 ms (z35) | 0.99 |
| ShareGPT 50: TPOT median | 9.00 ms | 8.34 ms (z27d) | 0.93 |
| ShareGPT 50: TTFT median | 50.4 ms | 1959 ms (z27d, before chunked prefill) | 39 |
| W3 32768/256: TPOT median | 9.43 ms | 9.58 ms (z36) | 1.02 |
| W3: TTFT median | 2623 ms | 114 s (z36) | 43 |

GSM8K, 5-shot, 200 questions:
- glm-vx scores 0.920, both with z27d's options (including `fuse_router` and `moe_mma`) and before them (z7).
- SGLang scores 0.915 (z6) and 0.935 (z9, SGLang's own runner). Its two runs differ on 14 questions, so all of
  these are the same accuracy.

Caveats:
- **SGLang ran once, on another VM, without speculative decoding.** Its fastest batch-1 configuration uses
  NEXTN, which typically cuts TPOT 1.5-2x. The same-VM rerun, with and without NEXTN, is still to do (item 9.4).
- **Prompt counts differ on W3.** glm-vx ran 2 prompts (`W3_PROMPTS=2`); SGLang ran 8.
- **ShareGPT's TTFT predates chunked prefill.** It has not been rerun since.
- **The glm-vx rows are single runs.** Each is one run of one server, not alternated rounds.

On 2026-11-18, when the plan below was written, the glm-vx column read:
- W1 TPOT 9.53 ms and TTFT 8681 ms (z10);
- ShareGPT TPOT 9.60 ms (z8 c);
- W3 TPOT 11.17 ms and TTFT 336 s (z8 c).

## The decode gap is in the server, not the step

The bare decode step, with no HTTP server on either side (z5, `compare.py`):

| context | glm-vx `validation/tp_real.py` | SGLang `sglang.benchmark.one_batch` |
|---|---|---|
| 1000 | 9.43 ms | 9.87 ms |
| 32768 | 10.78 ms | 10.42 ms |

- **Our step was already faster at W1's context.** Since z5, `moe_down2` (−0.29 ms, z8) and `fuse_router`
  (−0.31 ms, z10) took about 0.6 ms more off it. Expected: about 8.8 ms now. It has not been timed on its own.
- **Our server adds time; SGLang's removes it.** Our server takes about 0.7 ms a token longer than that step.
  SGLang's serves 0.7 ms faster than its own step, because it schedules step n+1 while the GPU runs step n.
- **Where our 0.7 ms goes.** It is per-token host work on rank 0 in the critical path:
  - the vocabulary's logits gathered from all 8 ranks, downloaded, checked and argmaxed in NumPy;
  - the scheduler's Python;
  - the command down the followers' pipes.

  tp_real's step itself also has about 0.3 ms of host work between graph replays: the embedding computed on the
  host and uploaded, the eager lm_head, and the gather (z5).

So items 1 and 2 below should put W1 decode below SGLang's on their own. Items 3 and 4 are the GPU-side margin.

## The plan, in order

### 1. Measure greedy decoding on the device (committed, f839322; unmeasured)

- **Change.** Each rank runs `argmax_pair` over its vocabulary rows and the ranks gather one (value, index)
  pair each. The host picks the largest pair, the lower rank on a tie. No logits are gathered or downloaded.
- **Expected.** −0.2 to −0.4 ms a token on W1.
- **Bits.** The same tokens as the host argmax.
- **Run.** `z12.sh`: first z5's prompt (its 32 greedy tokens must equal z11's server, which had the same
  options with the logits sent to the host), then W1, GSM8K 200, ShareGPT 50 and W3 on the final server.
  `z12.sh` and `greedy_check.py` are in the session scratchpad; z12 copies both into
  `evidence/h200-20261118-z12`.

### 2. The decode loop on the device: the host off the critical path

**What changes.** All of a decode step runs from device memory, so rank 0 can launch step n+1 before it reads
token n:

- The token id lives in a device buffer. A gather kernel in the graph reads it and copies the embedding row,
  from the table kept on every rank (bf16 154880 x 6144, about 1.9 GB of each H200's 141 GB).
- cos and sin come from a position-indexed rope table on the device. The step buffer (position, selected
  count) is advanced by a kernel, not uploaded each step as `forward()` does today.
- lm_head, `argmax_pair`, the all-gather of the pairs, and a small pick kernel all go inside the captured graph.
  The pick kernel takes the largest of the 8 pairs, the lower rank on a tie, and writes the token id for the
  next step. Every rank computes the same pick, so no rank needs to be told the token.
- Rank 0 sends the followers a token-less "step" command when it launches each step. A follower therefore reads
  step n+1's command while the GPUs are still busy with step n, and the pipe is no longer on the critical path.
- Rank 0 copies each token to the host asynchronously and handles it one step behind: streaming, detokenizing,
  EOS, stop strings and max_tokens. A request that stops wastes at most one step. Its cache is reset for the
  next request anyway (`ResidentSequenceModel.new_cache`).
- **Scheduler.** A pipelined greedy path for the single running request, in place of one synchronous
  `forward_greedy` per token. Sampled requests (temperature > 0) keep today's path.

**Expected.** The served TPOT comes down to about the step's GPU time: about 8.6-8.8 ms on W1 (SGLang: 9.18).

**Bits.** The same as item 1. The arithmetic is unchanged; only where it runs changes.

**Status: committed (3fc7f53); run on one H200, not yet under TP** (`evidence/h200-20261118-z16`, GLM-5.3's
first 4 trained layers). Enable it with `--tp-option device_decode=true` (since 0852e7b also at `--tp 1`).

- One GPU: the same tokens as item 1's server on every prompt. Decode drops from 1.673 to 1.248 ms a token at
  about 1000 tokens of context, and from 1.790 to 1.369 at 3000: about −0.42 ms a token.
- The loop one step ahead costs 0.01 ms a step more than the GPU's own back-to-back step (1.259 against 1.249 ms),
  so the served time is the GPU's.
- Still unrun: the NCCL all-gather inside the graph and the followers' commands (z13 in `z12.sh`).

- Kernels: gpu/spawn/decode_inputs and gpu/spawn/decode_next.
- ResidentGLM: `device_step`, `device_token` and `rewind`.
- Followers: the D, S and W commands.
- `ResidentSequenceModel.forward_greedy` runs a step ahead, and the scheduler passes `last=`.
- Runtime: page-locked `HostBuffer` and `DeviceTensor.download_async`.
- Tests: `gpu/test_tp.py::test_device_steps_give_the_greedy_tokens_one_step_ahead` gives `forward(logits='greedy')`'s
  tokens on one GPU and on two emulated ranks.
- The server's pair gather is NCCL's all-gather inside the step's graph. It has not been captured on GPUs yet.
- Next run: z13 in `z12.sh`.

**Done when:**
- z5's prompt gives z12's tokens;
- W1's served TPOT is within 0.1 ms of tp_real's step at the same context;
- gpu/test_tp's emulated-rank tests cover the pick and the device-side step buffer.

### 3. Fuse the all-reduce with the residual add and RMSNorm

**Why.** Two all-reduces a layer each run as their own kernel and are then followed by a separate
`residual_rmsnorm8`: 156 pairs a token. In z5 the all-reduces took 6.8 us each and the norms 2.9 us each
(1063 us + 449 us a step).

**Change.** One kernel does the one-shot sum, then the residual add and the norm:
- the sum runs in today's rank order;
- the residual add and RMSNorm use `residual_rmsnorm8`'s arithmetic.

SGLang fuses the same pair.

**Expected.** About −0.45 ms a token: the 156 norm launches and the gaps between them.

**Bits.** The same, provided the order of the sum and of the norm's reduction is kept. Verify with gpu/test_tp's
bit-exact tests and `real4-8` on the node.

**Status: committed (95f7b7a, with the 447e1d5 fix); bits checked on one H200, not timed under TP.** Enable it with
`--tp-option fuse_tp_norm=B`, where B is the number of blocks.

- `evidence/h200-20261118-z16`: the same bits as the NumPy model on 8, 4 and 2 ranks sharing one GPU, at 8, 16
  and 32 blocks, both eager and replayed from a graph.
- On one rank the kernel takes 6.06 us a call, against 3.09 us for `tp_all_reduce`; z5's `residual_rmsnorm8`
  took 2.9 us. So the fusion alone saves no local work, and any gain at 8 ranks has to come from the single
  NVLink crossing.
- The first GPU launch found a bug: `norm_arguments` left out the kernel's `arrivals` count. Fixed in 447e1d5.

What gpu/spawn/tp_sum_rmsnorm does:

- **The sum pushes instead of pulling.** Each value goes to every rank's inbox as a 64-bit word that carries the
  call number, and each rank polls only its own memory. The value crosses NVLink once and there is no flag.
  `tp_all_reduce` pulls: it raises a flag, waits for every rank's, then loads the data over NVLink, which costs
  two remote round trips.
- **The norm runs in the last block to finish.** It reproduces `residual_rmsnorm8`'s order at 1024 threads
  exactly. The same `lanes::sum` tree is the hand kernels' `vxk_block_sum`, and `sqrt.rn` and `rcp.rn` are used.

Checked so far:

- On the CPU host path at one rank, `residual_out` and `out` match the NumPy model of the hand order bit for bit
  (`gpu/test_spawn_vx_host.py::test_tp_sum_rmsnorm_one_rank`).
- Several ranks need GPUs. The run is `validation/tp_all_reduce_check.py --norm --norm-blocks B`, z14 in `z12.sh`.

Whether pushing beats today's 6.8 + 2.9 us a pair is the open question; z14 measures it.

### 4. FP8 tensor cores for the experts and the replicated projections

**Why.** At TP8 these kernels are limited by instruction issue, not memory bandwidth (ncu: DRAM 12-13%):

| kernel (z5 profile) | per step | data per call | bandwidth |
|---|---|---|---|
| `fp8_moe_cvt_down` (now `down2`, about 1.3 ms) | 1606 us | 12.6 MB | 0.6 TB/s |
| `fp8_moe_cvt_gate_up` | 990 us | 25 MB | 2 TB/s |
| `fp8_matvec_cvt_tiles3` (q_a + kv_a, the same on every rank) | 750 us | | 1.7 TB/s |

Today these kernels convert FP8 to float32 and multiply on the CUDA cores.

**Change.**
- Read the FP8 weights straight into tensor-core MMA (`mma.sync` e4m3, or `wgmma` on sm_90), accumulating in
  float32 and applying the 128-block weight scales.
- Quantize the activations to FP8 in groups of 128, as SGLang does before each FP8 GEMM. This is within the
  precision rule.

**Expected.**
- At about 3 TB/s, gate_up + down would take about 12.5 us a MoE layer, against about 30 us today: about
  −1.4 ms a token over 75 layers.
- tiles3 would save about −0.35 ms more.

**Bits.** Changed.
- Check each layer's error against the float32 path.
- Run GSM8K 200: it must fall inside SGLang's 0.915-0.935 spread.
- Run W1, ShareGPT and W3 again.

These kernels are also what item 5b needs.

**Measured on one H200 (z16, z17), one rank of 8, k = 9.** The probe is CUDA, not glm-vx code: `mma.sync.m16n8k32.e4m3`
with the FP8 weights loaded straight into each lane's registers. The floor is a kernel that only reads the bytes.

| MoE layer | gate_up | down | both |
|---|---|---|---|
| ours today, ncu cold (`cvt` + `down2`) | 13.3 us, 4.4 M instructions | 18.1 us, 8.6 M | 31.4 us |
| FP8 MMA probe, ncu cold | 13.7 us, 1.8 M | 9.8 us, 1.5 M | 23.5 us |
| FP8 MMA probe, graph of 75 layers | 11.7 us | 8.1 us | 20.0 us |
| floor, graph of 75 | 7.9 us (28.3 MB) | 4.75 us (14.2 MB) | 12.7 us (11.1 us as one kernel) |

- **down is limited by instructions.** FP8 MMA cuts them 6x and the time by about half.
- **gate_up waits on memory, not instructions.** At 26% of warp slots in use (14% in the probe), too few loads
  are in flight. MMA alone does not fix it.
- **The gain.** Over 75 layers, today to the probe is about −0.8 ms a token; today to the floor is about −1.4 ms.

**Kernels to write, in order** (the time a step is z5's TP8 profile at 1000 tokens):

1. **MoE down on the tensor cores: done on one H200, not yet on 8** (db1c749,
   `evidence/h200-20261118-z18`, `-z20`).
   - `ResidentGLM(moe_mma=True)`, `gpu/spawn/moe_mma/fp8_moe_mma16_down_at`: the FP8 weights unpacked to f16
     in registers, act in f16, `mma.sync.m16n8k16`.
   - 10.5 us against `down2`'s 18.5 (ncu, TP8 shapes), within 2e-4 of `down2`'s result.
   - On sm_90, `mma.sync` e4m3 is the same f16 HMMA after ptxas unpacks both operands (z19), so E4M3 activations
     buy no speed there.
   - Next: GSM8K and W1 on the 8x H200, then the router writing sorted ids, which removes the kernel's 1.7 us
     rank lookup.

   The plan as first written:
   **MoE down with FP8 MMA** (1.3 ms a step today, `down2`). Target 8 us a layer or less: about −0.7 ms a
   token, the largest single item. It needs Vx's tile matmul with f8e4m3 operands, and the A operand straight
   from registers (asked of vx-94). The probe's layout is the reference:
   - 16 rows a warp;
   - one warp an expert, 9 warps a block, the experts' sums added in expert order;
   - h quantized in each warp's 128-groups.
2. **MoE gate_up, more loads in flight** (990 us a step). Target about 9-10 us a layer: about −0.25 ms.
   - The CUDA-core kernel could already gain here, from more blocks, or two k-blocks loaded ahead without more
     registers.
   - Then MMA for the instruction count.
   - The probe's plain prefetch used more registers and got slower, so profile first: ncu's memory-in-flight
     counters, `moe_profile --detail`.
   - vx-94's reading (2026-11-19): `fp8_moe_cvt_gate_up` is bound by each warp's serial chain, not occupancy.
     - At maxnreg 104 an SM holds about 19.7 warps, and 9 × 256 rows fill that in one wave, so split-K adds
       nothing resident.
     - Each warp walks 12 tiles of 512 columns with about one tile in flight: 12 HBM round trips in a row, which
       fits 12.5 us at k = 7 and 8.
     - Most of its registers hold x and the scales, not weights.
     - The fix: a block's 48 KB of weights all in flight at once, by TMA into shared memory (4 blocks × 48 KB fit
       in 228 KB). `lanes::copy_async` uses TMA on sm_90 but refuses 1-byte tiles (E3003). Either Vx allows them,
       or the copy views the weights as 2-byte tiles.
3. **tiles3 with FP8 MMA:** q_a + kv_a + the indexer's wk, the same on every rank (750 us a step, 9.6 us a
   layer). It reads about 17 MB a call, so the floor is about 5.5 us: about −0.3 ms. Same form as gate_up.
4. **`fp8_matvec_cvt_tiles`** (752 us a step, two calls a layer of 4.7 us): already near its bytes' floor. Only
   once 1-3 are done.
5. **The small absorb kernels**: `cols_cvt` and `heads_cvt`, 650 us a step together. They are bound by
   latency, not bytes, so fusing them gains more than MMA would.

Each changes bits:
- check each layer against the float32 path;
- run GSM8K 200 within SGLang's 0.915-0.935;
- run W1, ShareGPT and W3 on the 8x H200.

**Vx.** Its tile matmul takes bf16 and f16 tiles in shared memory only. Asked of the Vx peers on 2026-11-18:
- vx-94: FP8 `mma.sync` m16n8k32 with register operands. It is waiting on the maintainer's priority, and will
  send PTX and a test kernel for the H200.
- vx-7e: NVFP4 / MX on Blackwell. Not for GLM-5.3, since FP4 is below SGLang's precision.

### 5. The prompt under tensor parallelism (TTFT)

**Why.** Under TP a prompt runs one token a step, about 9.5 ms each: TTFT is 8.7 s on W1 and 336 s on W3.

**a. `forward_many` under TP.** It runs 1-4 tokens a step and is used for MTP verification. It already works
on one GPU but raises `NotImplementedError` under TP. The scheduler already has a `batched_prefill` /
`prefill_chunk` hook.
- Change: the all-reduces take [count, hidden], and a new Lockstep command carries the tokens.
- Expected: about 1.5-2x on TTFT, a guess. Only the Linears read their weights once for the four tokens; the
  MoE, attention and indexer still run per token.

**b. Chunked prefill.** Chunks of hundreds of tokens, built from:
- item 4's FP8 tensor-core GEMMs;
- MoE GEMMs with the chunk's tokens grouped by expert;
- an MLA prefill attention kernel;
- the indexer over the chunk;
- all-reduces over [chunk, hidden].

This is the only route to a TTFT near SGLang's. The target is within 2x of SGLang on W1 and W3.

**5a gains little (2026-11-19).** `forward_many` reads each Linear's weights once for its tokens. Those Linears are
about 20 of a TP8 layer's ~120 us (z5), and forward_many runs them through `fp8_matvec4_rows` and the unfused
paths. That is about 10% on TTFT, not 1.5-2x. Skipped for 5b.

**5b design (2026-11-19).** `ResidentGLM.prefill_chunk(tokens)` takes M <= 2048 prompt tokens at positions
s..s+M-1 in one call on every rank. It leaves the caches that M `forward()` calls would, though not bit for bit:
its GEMMs quantize activations to e4m3 per 128 columns, as SGLang's block-FP8 prefill does. Decode is unchanged.

| part, a layer | how | kernels |
|---|---|---|
| norms, residual adds | over the M rows | `rmsnorm_rows` (exists), one add over M × hidden |
| q_a, kv_a, the indexer's wk, wq_b and weights_proj, q_b, o_proj, dense MLP, shared expert | block-FP8 GEMM, M padded to 4 | `gpu/cublaslt.py` `Fp8BlockMatmul` + `fp8_quant` |
| cache rows: kv_a's norm, rope, bf16 store; index keys | over the M rows | rows variants of `kv_rows_bf16_at`, `index_key_at` |
| attention (dense causal within index_topk) | M1: per token, today's kernels. M2: one launch, a count per query | `mla_tc_at` with per-query counts |
| q and value absorbs (W_UK, W_UV) | M1: per token. M2: GEMMs | |
| router | GEMM [M, 256] + a top-k a row | rows variant of `router_bf16` |
| routed experts | rows grouped by expert, grouped block-FP8 GEMM, each token's k rows combined in a fixed order | M1: cuBLASLt per expert. M2: a grouped kernel (asked of vx-94) |
| all-reduces | NCCL over [M, hidden]: the same bits on every rank | `collective.all_reduce` |
| indexer past index_topk (W3) | scores [M, N] on tensor cores, a top-k a query | later; until then tokens past index_topk run one at a time |

Estimates, not measurements, for W1's 1000-token prompt:

| milestone | TTFT |
|---|---|
| today | 8.7 s |
| M1 (attention per token, about 1.7 s of it) | about 2 s |
| M2 (attention in one launch) | about 0.3 s |
| grouped experts kernel | about 0.1 s |
| SGLang | 0.089 s |

Checks:
- prefill_chunk's caches and last hidden against M forward() calls, within tolerance, on the CPU emulator with
  per-row Linears;
- the first decode token's logits on the GPU;
- GSM8K and W1 on the 8x H200.

Peers (2026-11-19): vx-94 the grouped block-FP8 GEMM; vx-7e item 6's top-k.

**Status (2026-11-19, CPU emulator only; z32 is the first GPU run):**

| piece | option | commit | checked |
|---|---|---|---|
| norms, adds, SwiGLU over the rows; Linears over the rows (cuBLASLt rows or per row) | `prefill_rows`, `prefill_gemm` | e7fd339 | `forward()`'s bits with per-row Linears |
| sums over the rows under TP | `prefill_sum` | e7fd339 | `forward()`'s bits with 'rows', two emulated ranks |
| routed experts grouped by expert | `prefill_moe='grouped'` | e7fd339 | a NumPy model of the quantized experts, per layer |
| dense attention in one launch (kv_b expansion + causal `mha_prefill`) | `prefill_attention='mha'` | fd855f1 | logits within 1e-4; layer 0's caches bit for bit |
| scheduler and TP lockstep | `prefill_tokens`, Lockstep `C` | e7fd339 | scheduler test; emulated ranks |

Since then (main): the indexer's scores for a whole chunk in one launch on the tensor cores (`index_scores_chunk_at`), a
top-k a query in one launch (`topk_select_rows`), the dense attention on the tensor cores (`mha_prefill_tc`,
prefill_attention='mha_tc', z35). Past index_topk the attention is still `mha_prefill_sparse`, float32 on the CUDA cores,
after kv_b_proj over every cached key.

**Status (2026-11-25, branch ttft-bf16-gemm): TTFT's next two steps.**
- **The BF16 Linears over the rows.** The router's gate and the indexer's `weights_proj` are the checkpoint's BF16
  Linears, and `_prefill_linear` ran them a row at a time (and router_logits_rows on the CUDA cores: 4.1 ms for 1000
  rows at one TP8 rank). Now cuBLASLt's bfloat16 matmul over the rows, the rows rounded to bfloat16 first
  (`bf16_rows`), as SGLang's `linear_bf16_fp32` and `torch.mm(out_dtype=float32)` do. z63, two rounds on the 8x H200
  with z61's options: TTFT 626 -> 365 ms on W1, 114 -> 55 s on W3, TPOT unchanged, GSM8K 0.940 (one run), z5's greedy
  check now `tp_real`'s 32 tokens; z64: 30K passkey 5 of 5.
- **prefill_attention='mla_tc'.** Past index_topk, the attention in the absorbed form on the tensor cores, as SGLang's
  flashmla_sparse: q_latent = W_UK^T q_nope (one batched bf16 cuBLASLt matmul over the heads), `mla_prefill_sparse_tc`
  over each query's selected rows of the bf16 cache (one block a query for the rank's heads padded to 16; mla_tc_at's
  chunks of 32 rows), then W_UV (another batched matmul). No kv_b_proj over the cached keys. Within index_topk it is
  'mha_tc'. z66, one H200, one TP8 rank's shapes, 4 layers (diagnosis, one run each), a 2048-token chunk:

  | 78-layer GPU estimate | 'mha_tc' | 'mla_tc' |
  |---|---|---|
  | chunk at 2048 | 3302 ms | 376 ms |
  | chunk at 30720 | 3709 ms | 430 ms |
  | W1 (dense, 1000 tokens) | 256 ms | 262 ms, logits identical |

  Expected W3 TTFT: under 10 s from 55 s (SGLang 2.5 s). Not served yet. On z66's random weights the long chunks'
  logits differ from 'mha_tc''s by 17-25% of the largest (the CPU test with one full-indexer layer: within 1%), so the
  next GPU job runs the kernel's own GPU test against float64 first
  (`test_mla_prefill_sparse_tc_matches_float64_on_bf16_values`), then the 30K passkey and W3 on the real model (z67).
- **What a 2048-token chunk still costs with 'mla_tc'** (z66, per layer at 30720): a shared-indexer layer's attention
  2.8 ms, a full indexer's 5.7-6.8 ms, an MoE layer's FFN 1.9 ms. In the FFN, z33 timed the grouped GEMMs at 18432 rows:
  down 547 us (bf16 C), gate_up as one n=512 GEMM 312 us; prefill_chunk runs gate and up as two GEMMs. The attention's
  split needs an nsys profile of a chunk.

**Status (2026-11-26, one H200: evidence/h200-20261126-z68).**
- **The 'mla_tc' kernel is right on the GPU.** `test_mla_prefill_sparse_tc_matches_float64_on_bf16_values` passes on
  the H200 (both cases). The hardware suite on this branch passes (509).
- **Logits with one layer.** A dense layer with a full indexer, at a 2048-token chunk at 30720: 'mla_tc' differs from
  'mha_tc' by 6.3% of the largest logit, and the argmax agrees. With 4 layers (z66) the gap is 17-25%, and the CPU test
  is within 1%. So the kernel is not the cause. Whether the gap matters is for the real model's passkey and W3 (z67).
- **Where a 30720 chunk's GPU time goes** (nsys, 4 layers): 23 ms of kernels.
  - `mla_prefill_sparse_tc`: 2.3 ms a layer.
  - `index_scores_chunk_at`: 1.9 ms a full-indexer layer.
  - `topk_select_rows`: 0.8 ms.
  - `fp8_quant_groups`: 1.3 ms in 31 launches.
- **The host's fixed cost of a chunk, about 55 us a token, is fixed.** It was most of the chunk's wall time: 128 of
  152 ms at 4 layers.
  - **Cause:** each upload copied the chunk's embeddings three times on the host (`memoryview.tobytes` twice, then
    `create_string_buffer`), and the RoPE and step rows and the embeddings were built a token at a time.
  - **Fix:** uploads go straight from the array's buffer (`gpu/runtime._host_buffer`). The chunk's rows are array
    ops that give the same bits (`kernels/backend._rope_coefficient_rows`, `GLMModel._embeddings`).
  - **Result:** z71, 4 layers, 2 alternating rounds, logits identical:

    | | before | after |
    |---|---|---|
    | W1, 1000 tokens | 68-70 ms | 14.3-14.5 ms |
    | chunk of 2048 at 30720 | 149-155 ms | 44 ms |

    The GPU estimates are unchanged. The saving does not depend on the layer count: about 55 ms on W1's TTFT and
    about 1.6 s on W3's.
  - **Not covered:** the server reads embeddings through the safetensors reader, which still decodes a row at a time.

### 6. Long context: the indexer on every rank

**Why.** Our step grows 1.35 ms from 1000 to 32768 tokens of context; SGLang's served TPOT grows 0.25 ms.
gpu/tp.py keeps the DSA indexer the same on every rank, so all 8 score every key on its 21 layers.

**Profiled on one H200** (`evidence/h200-20261119-z23`, per rank, since every TP8 rank runs the full indexer).
A full-indexer layer at 32768 tokens:
- `topk_select_ilp_hist_at` 38.7 us;
- `index_scores_mma_hist_at` 7.5 us;
- MLA +1.8 us and the merge +2.1 us over 1000 tokens.

Over TP8's 21 full-indexer layers that is about 0.97 ms of the 1.35 ms growth, 0.81 ms of it top-k. SGLang's
`fast_topk_v2` does the same k = 2048 at 32768 in 21.4 us. So the first lever is our single-GPU top-k, about
−0.36 ms at SGLang's speed; splitting the indexer across ranks comes after.

**First, profile** (done above). nsys a 32K step and split it into indexer scores, top-k (`ilp_hist`) and sparse attention.
For comparison, SGLang's kernel sums at 32768 are in `evidence/h200-20261118-z5/nsys-sglang-32768_cuda_gpu_kern_sum.csv`.

**Then, likely:**
- Each rank scores its eighth of the keys and keeps its own top 2048.
- The ranks all-gather the (score, index) candidates and merge them to 2048.
- A key's score does not depend on the split, so the selection is the same, provided the merge breaks ties as
  the top-k does today.
- Also check whether SGLang's index keys are FP8. If they are, ours may be too.

### 7. The attention block's small kernels (found on one H200 and in z5's TP8 trace)

One TP8 MoE layer in z5, in order, in us:

| part | kernels |
|---|---|
| attention in | all-reduce 5.3, `residual_rmsnorm8` 3.1, `tiles3` 9.6, `rmsnorm_pair` 2.7, `tiles` (q_b) 3.9, `kv_rows_bf16_at` 1.9 (+ `index_key_at` 2.5 and `copy` 1.4 on full-indexer layers) |
| attention | `cols_cvt` 4.3, `rope_strided` 1.3, `mla_q_bf16_at` 2.2, `mla_tc_at` 8.2, `mla_flash_merge_at` 4.0, `heads_cvt` 4.0, `tiles` (o_proj) 6.1 |
| MoE | all-reduce 6.1, norm 2.8, router 9.5 + 5.9, gate_up 12.6, down 21.8 |

The small kernels (the norm pair, the cache rows, rope, `mla_q`, the merge, index key + copy) add up to about
12 us a layer, about 0.9 ms a step. Each is bound by its own latency, not its bytes. Fusions that keep the bits:
- the merge with `heads_cvt`: blocks per (head, rows of W_UV), each merging its head's 512 latents again;
- rope and `mla_q_bf16` into `cols_cvt`'s output;
- `rmsnorm_pair` in `tiles3`'s last block;
- the cache-row writes with the norms.

Each saves perhaps 1.5-4 us a layer. They can be developed and bit-checked on one GPU, but their times need TP8's
per-rank shapes.

Measured on one H200 since:
- `router_bf16`'s top-k in one warp: 12.2 to 10.5 us, the same bits (af6d4d2).
- `moe_mma` down: 10.3 us against `down2`'s 18.5 (item 4).

### 8. MTP speculative decoding under tensor parallelism (planned 2026-11-19)

**Why.** Our SGLang baseline (z6) runs without speculation, as benchmarks/SGLANG-SETUP.md requires. But SGLang can
serve GLM-5.3 with its MTP layer (`num_nextn_predict_layers: 1`, model.layers.78) as a drafter
(`--speculative-algorithm` NEXTN/EAGLE). At batch 1 that typically cuts TPOT 1.5-2x, which is far more than our
current ~7% lead (W1 8.55 vs 9.18 ms, z27d). To stay ahead of SGLang in its fastest configuration, we need MTP under
TP.

**What exists (one GPU, #16).**
- `ResidentGLM(mtp=True)`: `mtp_step` drafts with the MTP layer (its own MLA cache, indexer and MoE).
- `forward_many`: verifies 1-4 tokens in one step, with forward()'s bits.
- `rewind`, and `glm_vx/speculative.py`'s greedy accept loop.
- GPU-checked on the H100 (`test-speculative-resident`).
- Under TP, ResidentGLM refuses `mtp=True` and forward_many raises.

**Plan, in order:**
1. **Shard the MTP layer** as gpu/tp.ShardedModel shards a MoE layer: its heads, its experts' intermediate columns,
   the sums after o_proj and the FFN. eh_proj [hidden, 2 hidden] is replicated (75 MB FP8 a rank), or split by
   columns with one more all-reduce. enorm, hnorm and the shared head's norm are replicated; lm_head is the
   model's, vocabulary-split.
2. **Verify under TP with prefill_chunk.** It now runs any number of tokens under TP.
   - It needs a per-row greedy output: argmax_pair over each rank's vocabulary rows for every row, and one
     all-gather of [rows, 2] pairs.
   - It also needs the rows' final hidden states, for the next draft.
3. **Make a 2-4 row step cheap.** cuBLASLt rows and the grouped MoE are tuned for big chunks. For k + 1 <= 4 rows,
   the step graph should run the decode kernels:
   - Linears reading each weight once for up to 4 rows (cvt, as fp8_matvec4_rows does for x4);
   - attention a row at a time with mla_tc_at;
   - the routed experts a row at a time.
   - The experts are the cost: k = 1 roughly doubles the MoE bytes. Expected cost of a 2-row verify step is about
     1.35x a decode step. With ~1.8 tokens accepted a step, that is ~1.3x TPOT. k = 2-3 gains more if acceptance
     holds (estimates, to measure).
4. **Accept on the device** (as device_decode): compare drafts with the verify step's argmax on the GPU, write the
   accepted count and the next token to the step buffer, and launch the next draft before the host reads anything.
5. **Lockstep and scheduler.** New follower commands for the draft and verify steps; glm_vx/speculative.py over
   Lockstep.
6. **Checks.**
   - Greedy output equal to non-speculative greedy, up to the verify path's rounding.
   - GSM8K.
   - The acceptance rate on W1 and ShareGPT.
   - TPOT against SGLang with `--speculative-algorithm NEXTN` on the same VM, both engines in one session.

Peers could take a multi-row MoE kernel (2-4 tokens' experts in one launch, a shared expert read once) and
multi-query mla_tc_at (k + 1 queries a launch).

**Status (2026-11-19 night, CPU emulator only; nothing measured on a GPU yet).**
- Step 1 done (177727b): gpu/tp.py's rules shard model.layers.78 like a MoE layer; eh_proj is replicated.
- Step 2 is done another way. forward_many (the decode kernels a row at a time, not prefill_chunk) runs under TP:
  per-row all-reduces, and argmax_pair per row with one all-gather of the pairs. lm_head is read once a verify step
  with bf16_matvec4_rows (ed9d2c0). Two emulated ranks give greedy decoding's tokens with 1 and 3 drafts a step.
- Step 5 done (c046fc5 and later). gpu/speculative.Speculator takes a step at a time.
  - `ResidentGLM(mtp=True, mtp_drafts=K)` makes ResidentSequenceModel serve greedy requests through it. It keeps
    the prompt's hidden states from prefill_token or prefill_chunk.
  - The scheduler emits each step's tokens with the stop and length checks.
  - Under TP, rank 0 sends `V token budget`, and each follower (tp_serve.replay) runs its own Speculator over the
    same prompt state.
  - Serve with `--tp-option mtp=true --tp-option mtp_drafts=3`.
- Step 4, its first half: a round on device inputs (`ResidentGLM.device_drafts()`: graph=True with gpu/spawn's
  rows_inputs and token_next built).
  - Before, every MTP step and verify step uploaded its inputs. `upload()` waits for all the context's work
    (gpu/runtime.py), so each draft cost two waits (the upload, the token read back), and the verify step two more.
  - `rows_inputs` makes an MTP step's or a verify step's inputs on the device, from device_step's embedding and
    position tables. The token comes as a value, or as a draft from the round's token list.
  - `mtp_step(draft_slot=j)` leaves draft j in that list (`token_next`), and the next draft reads it
    (`token_slot`). `forward_many(drafts=K)` verifies them and reads the tokens and the drafts back once.
  - The accepted drafts' catch-up rows use device inputs too. A round uploads nothing and waits once.
  - The tokens and per-round acceptance equal the host round's (emulator: one GPU, and two ranks with the served
    options). `mtp_device_inputs = False` keeps the host round, for an A/B.
  - Not done: launching the next round's first draft before the host reads the verify step (accept on the device).
- Step 3 (the cheap 2-4 row step: multi-row MoE) is not done.
  - With graph=True, forward_many and mtp_step are graphs of their own: one per token count, and one per
    reuse_selection.
  - The routed experts still run a row at a time. Step 3 is to read them once.
  - A verify step sums all its rows over the ranks in one all-reduce per sum point (`_tp_sum_rows`), not one per
    row: 2 a layer, as decode. Bits are per-row _tp_sum's (rank-order sums per element).
    - Checked on two emulated ranks with the all-gather sum.
    - The one-shot (PeerSum) form, with one PeerSum per row count, is checked only on a GPU (tp_real --mtp).
  - The verify step runs its row-wise steps (RMSNorms, residual adds, the FFN's copies) once over the rows, with
    their bits. On the tiny model it launches 600 kernels against 147 for a decode step (4 rows). The rest is
    per row: attention, the router, the routed experts, RoPE, SwiGLU.
  - Then the experts' sums and the heads' values go straight into each token's row (no copies), q_a's RMSNorm runs
    once over the rows, and the dense MLP's SwiGLU once over them. With the served options on the 4-layer FP8 model:
    a decode step 94 launches, the verify step of 1, 2, 4 tokens 118, 183, 315 (125, 202, 358 before): about 16 a
    layer for each token after the first. The per-row rest is attention (cache rows, the indexer, MLA), RoPE, the
    router and the routed experts: step 3's multi-row kernels.
  - mtp_step(head=False) writes the MTP layer's cache rows without the shared head or lm_head. It is used for the
    accepted drafts' rows and the prompt's rows.
  - TTFT with MTP: the prompt's MTP rows run with prefill_chunk's kernels.
    - `mtp_prefill_chunk`: the MTP layer over a chunk's rows, with eh_proj's input rows from `concat_rows`.
    - gpu/speculative.PromptRows runs it after each prefill_chunk, so one chunk costs one mtp_prefill_chunk and one
      mtp_step (the chunk's last row waits for the next token). Before, it was one mtp_step a prompt token.
    - Rank 0 and the followers each keep a PromptRows.
  - The first GPU run (validation/tp_real --mtp K) will show what this costs. Its `mtp_costs` (at the 1000-token
    context) times a forward() step, a device step (the served greedy path), the verify step of 1-4 tokens, an MTP
    draft and an MTP catch-up row.

**Status (2026-11-23): the target, and the step-3 pieces so far (CPU emulator only).**
- **What SGLang does with MTP on our node** (z61, three rounds on the same 8x H200, EAGLE 5 steps, 6 draft tokens):
  2.19 ms a token on W1, 3.86 on ShareGPT, 2.27 on W3, against our 8.52 / 8.30 / 9.54 without MTP. Its verify
  rounds take about 13 ms and accept a median 3.9-4.0 tokens.
- **What that asks of us.** With the same acceptance (the same MTP layer, greedy), a round of 5 drafts and a
  6-token verify step has to fit in about 12.7 ms to match ShareGPT. That is a verify step of about 1.3x a decode
  step and drafts of about 0.3 ms.
- **Why today's verify step can't.** Attention, the indexer, RoPE, the router and the routed experts run once per
  token. Each extra token costs about 16 launches a layer and, by the decode profile, roughly 4-5 ms over 78 layers,
  so speculation would about break even.
- **`many_moe='grouped'`** (new option, default 'rows'): with two tokens or more, a verify step's routed experts
  take prefill_moe='grouped''s path: the router over the rows, then one grouped block-FP8 GEMM each for gate, up
  and down. So each distinct expert is read once for every token that picked it. Its buffers are sized for
  MANY_TOKENS (_many_grouped_capacity), so the GEMM's grid fits a verify step, not a 2048-row chunk. Its values
  are close to forward()'s, not equal (e4m3 inputs, as SGLang's); one token keeps forward()'s kernels.
- **MANY_TOKENS 4 -> 8:** fp8_matvec4_rows and bf16_matvec4_rows take slabs of four rows, still forward()'s bits a
  row with fp8_kernels='x4'.
- **validation/rank_profile.py `--verify`:** times forward_many of 1-8 tokens at one TP8 rank's shapes on one GPU,
  against the decode step. `--nsys-verify N` profiles one replay. Run with `--options '{"many_moe": "grouped"}'` and
  without for the A/B.
- **`many_attention='rows'`** (new option, default 'tokens'; needs graph, fused_attention and mla_kernel='tc'):
  a verify step's attention with each kernel launched once for all its tokens, not once a token. Seven new
  kernels, each the decode kernel with a row dimension, reading each token's position, counts and cos and sin from
  its input row, so a graph of a token count replays at any position:
  - `kv_cache_rows_at`: both cache rows (kv_a_layernorm, RoPE, bf16), for `_rmsnorm` + `kv_rows_bf16_at` a token.
  - `index_key_rows_at`: the indexer's key rows, for `index_key_at` a token.
  - `fp8_matvec_cols_cvt_rows` and `fp8_matvec_heads_cvt_rows`: the two FP8 absorbs.
  - `mla_q_rope_bf16_rows_at`, `mla_tc_rows_at` and `mla_flash_merge_rows_at`: the queries, MLA and the merge.
  - Past index_topk, each token's indexer scores and top-k still run a token at a time (`_index_scores`, split out
    of `_index_core`), after one launch each for the queries' RoPE (`iq_rows_prefill`) and the head weights' scale.
  - The cache rows are written for all the tokens first; a token's selection never holds a later token's position,
    so the results do not change.
  - On the CPU emulator, each kernel is its decode kernel a row at a time, bit for bit
    (gpu/test_spawn_verify_host.py), and forward_many with 'rows' gives many_attention='tokens''s bits: logits and
    every cache byte, on one rank and on two ranks with 8 heads padded to 16 (gpu/test_resident_many.py). The
    served index kernels (index_mma) run only on a GPU, so the CPU tests use index_scores_at and topk_select_at.
  - Launches a layer for the attention after the projections: 7 a token before (9 to 13 on a full indexer's
    layer, 1 in 4 of GLM-5.3's layers), 6 for all the tokens now (8 to 10 on a full indexer's layer, plus 2 a
    token past index_topk). Not run on a GPU yet.
- **Next, in order:**
  1. One GPU: rank_profile --verify 1,2,4,6,8 with and without `{"many_moe": "grouped", "many_attention": "rows"}`
     (and each alone), `--nsys-verify 6`, which waits on the budget.
  2. The remaining per-token work: the indexer's scores and top-k past index_topk (a rows scores kernel that
     reads each key once for all the tokens), and accept on the device.
  3. Then 8 GPUs against SGLang with MTP, three rounds.

### 9. Decode ideas from Xingyu Dang's megakernel post (vx-7e's summary, 2026-11-19; not filed as issues yet)

Source: https://dangxingyu.github.io/megakernel/ (repo github.com/dangxingyu/megakernel-zoo). Per vx-7e's summary:
one decode megakernel per model, batch-1 decode 1.13-1.77x the best of SGLang/vLLM. Prefill is their weak side, so
nothing here changes item 5b. All estimates below are unmeasured.

1. **Overlap kernel boundaries (Hopper's programmatic dependent launch, PDL).**
   - The next kernel starts early and loads its weights, which do not depend on the previous kernel; it waits
     (griddepcontrol.wait) only before reading activations. PDL works inside CUDA graphs.
   - z5's step had 1521 kernels: a 9.83 ms span, 9.14 ms busy, plus each kernel's ramp-up and drain.
   - Their grid barriers in place of 181 boundaries took Qwen3-8B from 7.37 to 6.46 ms.
   - Guess: 0.5-1.5 ms a step.
   - Needs Vx (emit griddepcontrol; hoist weight loads above the wait, an MLIR pass) and a launch attribute in
     gpu/spawn/launch.py. vx-7e offers the Vx side. Later, Vx grid barriers between `across blocks` loops would
     allow a megakernel a layer.
2. **Prefetch the next weights into L2 during the all-reduces.**
   - HBM is mostly idle during the 156 all-reduces a step (5.07 us each, z27a).
   - Idle blocks could pull the next projection's weights (tiles3: ~17 MB a rank; the 50 MB L2 holds it) into L2.
   - Needs an L2 prefetch lane routine in Vx. Guess: ~0.2 ms a step.
3. **Independent kernels at the same time.**
   - Graph branches during capture: the indexer path beside q_b/kv, and the one-block norms and small glue beside
     the GEMVs.
   - No Vx change, the same bits. Guess: 0.2-0.5 ms a step.
4. **Timing method.** Both engines in one job on one VM: alternate which goes first, restart the servers each
   round, three rounds. This replaces glm-vx z35 against SGLang z6 on another VM before any claim is published.
5. **An audit before a number counts.** Check glm-vx for the classes their audits caught:
   - KV writes past max_tokens;
   - claims of bit identity that do not hold;
   - double rounding (e.g. scores rounded to bf16 twice);
   - different tokens under load than alone, once batching exists;
   - prefix-cache matches by hash only.

Not taken for GLM-5.3:
- lossless 12-bit weights: ours are FP8 already;
- a bf16 all-reduce: our 24 KB messages are latency-bound, and it changes bits;
- a low-precision lm_head shortlist, layer-0 lookup tables: each under 0.5% of a step.

## Expected totals (estimates)

| after | W1 served TPOT | vs SGLang 9.18 |
|---|---|---|
| today (z10) | 9.53 ms (measured) | 1.04 |
| 1 + 2 | about 8.6-8.8 ms | about 0.95 |
| + 3 | about 8.2-8.4 ms | about 0.90 |
| + 4 | about 6.8-7.2 ms | about 0.76 |

## Where the work happens

- **Local, while the node is down:**
  - item 2's device step: the embedding gather, rope table and step-buffer kernels, the pick kernel, the
    Lockstep "step" command and the pipelined scheduler path;
  - item 3's kernel.

  Both get unit tests against the emulated ranks.
- **On the node, in order:**
  1. z12 (item 1);
  2. item 2's served W1 and tokens check;
  3. item 3's `real4-8` bits and W1;
  4. the 32K profile (item 6);
  5. then items 4 and 5 with a GSM8K run for each change that alters bits.
- **Each result** goes into its own `evidence/h200-YYYYMMDD-zN/README.md` and a comment on #63.
