# Each served kernel that had hand-written PTX, as PTX and as Vx, on one H200 (2026-12-11)

The question: is every kernel that glm-vx writes in Vx at least as fast as its hand-written PTX version? This
folder times every kernel `glm-vx-serve` runs whose source ever had hand-written inline PTX, both ways, in one
run on one H200. Each kernel is built by the same compiler (Vx 8b955de6e) from both sources, and timed in the
decode, prefill, batched and MTP passes that launch it.

## Result

Where main serves the Vx version, the Vx version is as fast as the PTX or faster. Main keeps four pieces as PTX.
Written as Vx too (allvx against main), each one makes its kernel slower, which is why they stay PTX:
- the routing helper: 0.7%;
- `%laneid`: 1.9% at 30k context, none at 8k;
- the MTP-verify and batched indexer warp bodies: 3.0% and 3.7%;
- `mbarrier.init`: 0.2% in the prefill GEMM, and 5.6% in the batched GEMM, the noisiest kernel here.

Median launch time in µs: the median of two runs' medians, with each run's median over all of that kernel's
launches. Ratios below 1 mean Vx took less time. The three builds (described under "The three builds") are allptx
(the hand-written PTX put back), main, and allvx (every PTX piece left on main written as Vx).

| Kernel | Path | Hand-written PTX it had | PTX | main | Vx | **Vx / PTX** | On main |
|---|---|---|---|---|---|---|---|
| `fp8_moe_vxmm16_down_at` vs `fp8_moe_mma16_down_at` | decode, MoE down | the whole warp body: 408 PTX instructions | 9.32 | — | 7.20 | **0.772** (0.778 with the routing in Vx too) | Vx, behind `--moe-mma vx16` |
| `index_scores_chunk_at` | prefill, indexer scores of a chunk | warp body, q copy, `%laneid` | 370.69 | 319.26 | 319.50 | **0.862** at 8k, **0.957** at 30k | Vx |
| `fp8_gemm_grouped_loop_m64` | batched decode, routed experts | TMA, barrier and bf16 helpers; wgmma; `mbarrier.init` | 56.20 | 54.52 | 57.56 | main **0.970**; with `mbarrier.init` as an op too, **1.024** | Vx, but `mbarrier.init` stays PTX |
| `fp8_gemm_grouped_m64` | prefill, routed experts | the same helpers | 157.13 | 157.10 | 157.38 | main **1.000**; with `mbarrier.init` as an op, **1.002** | Vx, but `mbarrier.init` stays PTX |
| `index_q_bf16_at` | prefill, indexer q to bf16 | one load and convert | 10.73 | 10.73 | 10.72 | **0.999** at 8k, **1.002** at 30k | Vx |
| `index_scores_mma_hist_at` | decode, indexer scores | warp body, `match.any`, `popc`, `%laneid` | 9.54 | 9.55 | 9.73 | main **1.002**; with `%laneid` as an op too, **1.020** (30k) | Vx, but `%laneid` stays PTX |
| `fp8_moe_vxmm16_down_at`'s routing | decode, MoE routing | ballot, shuffles, `bfind` (~45 instructions) | 7.20 | 7.20 | 7.25 | **1.006** | PTX |
| `index_scores_mma_hist_rows_at` | MTP verify, indexer scores | warp body | 7.33 | 7.36 | 7.58 | **1.034** | PTX |
| `index_scores_mma_hist_slots_at` | batched decode, indexer scores | warp body | 28.46 | 28.51 | 29.57 | **1.039** | PTX |

`index_scores_mma_hist_at` at 8k context: 5.20 / 5.22 / 5.22 µs, so main 1.004 and Vx 1.004. All rows and runs are
in [`runs/table.md`](runs/table.md).

The MoE down projection, also timed alone (`moe_down_bench.py`: L2 flushed before each launch, 3 rounds of 50):
`fp8_moe_vxmm16_down_at` / `fp8_moe_mma16_down_at` = 0.878 and 0.879 with the PTX routing (main), and 0.867 and
0.883 with the plain-Vx routing (`runs/mb-*.json`). In the decode step, with the weights in L2 as a real step finds
them, the ratio is 0.772.

**The same bits.** In all five kinds of run, all three builds wrote the same tokens, and the same logits where
the run writes them (`runs/jkab.log`: 18 `same` lines, 0 `FAIL`).

**Noise.** Kernels that are the same PTX in all three builds (40 to 52 of them a run type, each launched at least
20 times and at least 2 µs) differ between builds by a median of 0.18% to 0.31%. The largest difference is 2.5%,
in a 2.4 µs cuBLASLt `splitKreduce_kernel`. For the kernels in the table, the two runs of a build agree within
1.2%, with two exceptions:
- `fp8_gemm_grouped_loop_m64` differs by 2.0% between runs. Its three builds still rank the same way in both:
  allptx 56.74 and 55.65, main 55.07 and 53.98, allvx 57.31 and 57.82.
- `index_scores_chunk_at` in the MTP run differs by 2.2%, over only 18 launches. The d8f16 and d30f16 rows use
  15 and 70 launches and agree within 0.8%.

**Whole runs.** The sum of all kernel time in a run moves by at most 0.3% between builds, and allptx is the
highest in all five run types: d8f16 320.2 / 319.9 / 319.8 ms (allptx / main / allvx), d30f16 1010.2 / 1007.6 /
1007.6, b16 3366 / 3359 / 3356, mtp3 712.1 / 711.3 / 711.3.

## Registers and spills (ptxas 13.1, sm_90a)

| Kernel | allptx | main | allvx |
|---|---|---|---|
| `index_q_bf16_at` | 14 regs | 13 | 13 |
| `index_scores_chunk_at` | 128 | 129 | 129 |
| `index_scores_mma_hist_at` | 134 | 134 | 134 |
| `index_scores_mma_hist_slots_at` | 132 | 132 | 130 |
| `index_scores_mma_hist_rows_at` | 136 | 136 | 136 |
| `fp8_gemm_grouped_m64` | 161 | 161 | 164 |
| `fp8_gemm_grouped_loop_m64` | 192 | 192 | 194 |
| `fp8_moe_vxmm16_down_at` | 52 | 52 | 52 |
| `fp8_moe_mma16_down_at` (same in all) | 72, 260 B spills | 72, 260 B spills | 72, 260 B spills |

No other kernel here spills. The inline-asm blocks in each build's PTX are in
[`runs/ptxas-static.txt`](runs/ptxas-static.txt). In allvx the only asm text left is what the compiler emits
itself: an `exit;` and the `wgmma` blocks MLIR prints. None of allvx's sources has an `inline_asm`.

## The three builds

[`make_variants.py`](make_variants.py) makes all three source trees from glm-vx main at `9f2a8b7`. Its output
matched, file for file, the trees this run used. In each one only the kernels named below change; every other
kernel's PTX is byte-identical in all three builds.

- **allptx**: every served kernel that once had hand-written PTX, with that PTX back. Each piece is the source
  from before the commit that converted it, with `unsafe { }` around each `mlir!` block (the Vx syntax since
  `e0eabd5`):
  - `index_q_bf16_at` from before `3adb247`;
  - `index_scores_chunk_at` from before `2bbe27d`;
  - `index_scores_mma_hist_at`'s warp body as `gen_index_mma.py`'s PTX (before `b19985a`), and `match.any.sync`
    and `popc` as PTX (before `75986e1`);
  - the FP8 GEMMs' `sm90.vx` from before `06f62a3`/`aad846a`, and their wgmma from before `78de6ba`.
- **main**: glm-vx main as it is.
- **allvx**: every piece main keeps as PTX, written as Vx:
  - `index_scores_mma_hist_rows_at` and `_slots_at` with the ops warp body;
  - `%laneid` as `nvvm.read.ptx.sreg.laneid`;
  - `mbarrier.init` as `nvvm.mbarrier.init`;
  - `fp8_moe_vxmm16_down_at`'s routing in plain Vx (from `57de5ff`).

So for kernels main serves as Vx, "Vx" is main's version (and allvx's). For the pieces main keeps as PTX, "PTX"
is main's version (and allptx's).

Built on the dev box by Vx 8b955de6e (`vxc` 0.0.6, the version glm-vx pins), with ptxas 13.1 checking each kernel:

```
export PYTHONPATH=$TREE PTXAS=/usr/local/cuda-13.1/bin/ptxas    # and VXC etc. for Vx 8b955de6e
# main: every kernel (gpu/spawn's top-level kernels were run 12 at a time, the same build.py commands)
bash gpu/build.sh && bash gpu/spawn/build.sh && bash gpu/spawn/fp8_gemm/build.sh
# allptx and allvx: the three folders that change
bash gpu/spawn/index_mma/build.sh && bash gpu/spawn/moe_mma/build.sh && bash gpu/spawn/fp8_gemm/build.sh
```

Each `build-<name>` is main's `gpu/build` with that tree's `spawn/index_mma`, `spawn/moe_mma` and `spawn/fp8_gemm`
laid over it. The `lib*.so` host libraries are left out, because `glm_decode` reads only the `.ptx` and `.json`
files.

## The runs ([`jkab.sh`](jkab.sh))

Setup:
- **Model:** the 12-layer proxy of one GLM-5.3 TP8 rank plus its MTP layer, with random weights
  ([`write_rank_proxy.py`](write_rank_proxy.py) `--layers 12 --mtp`). The experts and linear layers have one
  rank's shapes. The attention has 16 heads, and the indexer has its 32 heads of 128.
- **Program:** `glm_decode` built on the box from main, with
  `--prefill-rows 2048 --prefill-attention mla_tc --prefill-wk bf16 --prefill-embed device`.
- **Timing:** each run under `nsys --trace=cuda --cuda-graph-trace=node`, then [`kstats.py`](kstats.py) for every
  kernel's launches and median.
- **Runs:** each build twice, in the order allptx, main, allvx, then allvx, main, allptx.

| Run | What | The kernels it times |
|---|---|---|
| d8f16 | 8k-token prompt (prefill in 2048-row chunks), then 64 greedy steps, `--moe-mma f16` | `index_scores_mma_hist_at`, `fp8_moe_mma16_down_at`, prefill's `index_scores_chunk_at`, `index_q_bf16_at`, `fp8_gemm_grouped_m64` |
| d8vx16 | the same with `--moe-mma vx16` | `fp8_moe_vxmm16_down_at` |
| d30f16 | 30k-token prompt, then 64 steps | the indexer kernels at a longer context |
| b16 | `--batch 16`: 16 prompts of 8k, then 24 steps | `fp8_gemm_grouped_loop_m64`, `index_scores_mma_hist_slots_at` |
| mtp3 | 8k-token prompt, then 64 tokens with `--mtp 3` | `index_scores_mma_hist_rows_at` (the verify step) |

Then `docs/benchmarks/2026-11-20-h200-moe-down/moe_down_bench.py` ran on main's and allvx's `moe_mma` builds.

Each kernel ran in the pass it serves, with the caches as that pass leaves them. `fp8_gemm_reduce` and
`fp8_gemm_m64` had PTX versions too, but these paths never launch them.

| | |
|---|---|
| GPU | one NVIDIA H200 (143771 MiB), driver 580.196.07, Nebius gpu-h200-sxm 1gpu-16vcpu-200gb, eu-west1, image ubuntu24.04-cuda13.0 |
| Run | 2026-12-11 05:42–06:02 UTC (setup 66 s, `glm_decode` build 728 s, 30 runs of 10–17 s); about $0.93 |
| Scripts | [`setup-kab.sh`](setup-kab.sh) (toolchain bundle, venv, z3), [`jkab.sh`](jkab.sh), [`kab_table.py`](kab_table.py) (`python3 kab_table.py runs`) |

## Caveats

- **Today's compiler.** The PTX versions are the old sources built by today's compiler, not November's binaries.
  The difference between the two versions is only the source.
- **Two runs a build, one day, one GPU.** Differences under about 0.5% are within noise.
- **`index_scores_chunk_at`.** Its 14% gain (8k) was not measured when it was converted on 20 Nov ("No GPU ran the
  kernels yet", `2bbe27d`); this is its first A/B. The gain is the ops body's; main's later `%laneid` op (`6522a05`) measured the same on 10 Dec.
- **The routing helper.** The 1.006 is the plain-Vx version from `57de5ff`, the best of the five versions timed on
  10 Dec. Vx has no ballot or `bfind` yet.
- **`fp8_gemm_grouped_loop_m64`.** Main is 3% faster than all-PTX here, through the helpers as ops (`06f62a3`,
  `aad846a`), but this kernel is the noisiest one in the table (see Noise above).
- **Not served.** The kernels only the Python engine reaches, and the probes, are not in this table; the indexer
  ones were timed on 20 Nov (`docs/benchmarks/2026-11-20-h200-index-scores`).

## Files

- `make_variants.py`: the three source trees.
- `setup-kab.sh`, `jkab.sh`: the box's setup and job.
- `kstats.py`, `kab_table.py`: each kernel's launches and median in an nsys trace, and the table.
- `write_rank_proxy.py`: the proxy model.
- `runs/`:
  - `jkab.log`: each step, with the bit comparisons;
  - `<run>-<build>-<rep>/kstats.txt` and `log.txt`;
  - `mb-<build>-<rep>.json`: the MoE microbenchmark;
  - `ptxas-static.txt`: asm blocks, registers and spills;
  - `table.md`: `kab_table.py`'s full output;
  - `setup.log`.
