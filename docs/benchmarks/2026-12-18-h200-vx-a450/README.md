# Vx 8b955de6e against a450a22f9, on one H200 (2026-12-18)

The question: can glm-vx move from Vx 8b955de6e, the compiler of v0.6.0 and of every published number, to Vx
a450a22f9 (main of 15 Dec), with the same results and no kernel slower? a450a22f9 frees the borrowed temporaries
that 8b955de6e leaks (vx-lang/Vx#4591 and #5019; `tests/test_vx_leaks.py`).

## Result

- **The same bits.** glm_decode wrote the same tokens, and the same logits where the run writes them, with both
  compilers: all five run types, twice each (`runs/jvxup.log`: 18 `same` lines, no `DIFF`).
- **glm-vx-serve** built by each compiler, both serving at once (`--tp 1`, the 4-layer FP8 proxy, through
  glm-vx-front): 10 of 10 HTTP requests got the same replies (greedy, streamed and sampled, on 16- and 2,100-token
  prompts; `runs/serve/compare.log`).
- **Three kernels were slower** with a450a22f9 as glm-vx's source stood (`runs/kernels-a450.txt`), all others the
  same (median ratio 1.000):

  | Kernel | Path | 8b955de6e | a450a22f9 | Why |
  |---|---|---|---|---|
  | `fp8_quant_rows` | prefill, MTP verify | 495.75 µs | 518.58 µs (+4.6%) | `r as i32` now saturates (Vx 31953a676): a NaN test and two range tests a value |
  | `fp8_quant_groups` | prefill, batched decode | 39.47 µs | 41.52 µs (+5.2%) | the same, in `vxk_fp8_encode` |
  | `rmsnorm_pair` | decode | 2.69 µs | 2.75 µs (+2.2%) | a call in each branch of an `if` became two copies of the row's code |

  The whole run's kernel time rose 0.3% to 0.7%.
- **Fixed in glm-vx's source.** `r` is a whole number from 0 to 16 in both encoders, so an `mlir!` block with
  `llvm.fptosi` converts it with no tests, as `as` did with 8b955de6e. `rmsnorm_pair` now chooses its arguments
  and calls the row once. ptxas 13.1 (sm_90) gives each of the three exactly 8b955de6e's SASS. On the H200
  (`jfix.sh`, `runs/jfix.log`, `runs/kernels-a450-fixed.txt`), alternating the builds twice:

  | Run | 8b955de6e, kernel time | a450a22f9 + the fixes | `fp8_quant_rows` | `fp8_quant_groups` | `rmsnorm_pair` |
  |---|---|---|---|---|---|
  | d8f16 | 318.6, 318.5 ms | 318.8, 318.5 ms | 1.001 | 1.001 | 1.000 |
  | b16 | 3350.2, 3350.2 ms | 3350.0, 3349.4 ms | 1.000 | 0.999 | — |
  | mtp3 | 711.4, 711.4 ms | 711.1, 711.3 ms | 1.000 | 0.997 | 1.011 (2.66 / 2.69 µs) |

  The tokens and logits are still 8b955de6e's.
- **Hardware tests** with a450a22f9 (its kernels built on the box): the kernel tests 450 passed, 7 skipped (cuBLASLt
  has no algorithm for 6 shapes; no INT4 checkpoint), 1 xfailed. Vx's own launches: 471 passed, 99 passed with
  `VX_CUDA_SYNC=1`, and the CUDA graph tests 8 passed. The one failure in each launch run is
  `test_every_kernel_has_a_case`, which fails on a CPU too: some built kernels have no launch case (as with
  8b955de6e on 29 Nov).

Not covered: more than one GPU (Vx's collectives, `--tp 8`), and GLM-5.3 itself. On the dev box, the static launch
check (`check_decode.py --static`) gives the Python engine's 396 launches and 117 other events, uploads and weights,
with either compiler.

## What else changed with a450a22f9

- **Building is 10 to 15 times faster.** Vx proves with its own solver, a library, not a z3 process. On the dev
  box: glm_decode 38 s against 554 s, glm-vx-serve 51 s against 806 s, glm-vx-front 11 s against 54 s. The library
  is built after `cargo build` with `scripts/build_solver_library.sh target/release/vxc`; without it every proof
  fails (E8006). `scripts/pod_build_bundle.sh` now puts it in the bundle.
- **PTX.** 40 of the 183 PTX files differ from 8b955de6e's; 25 of them assemble to the same SASS (labels, comments,
  the order of two instructions). The others: the three kernels above, the float casts of `glm_vx_gpu_router` (not
  launched by glm-vx-serve), and in the top-k kernels a shift's amount masked to its width (an `and` a shift).
  `topk_select_rows`, the one of those that glm-vx-serve launches, took 391.5 µs with both. `topk_select_warp_at`
  (the Python engine's) needs 28 registers at sm_80, not 27: `gpu/spawn/ptx_pins.json`.
- **Programs.** glm_decode is 2.0 MB, not 2.8 MB; glm-vx-serve 2.4 MB, not 3.2 MB. `--audit` lists the same 292
  trusted items.

## Why a450a22f9

- **v0.0.7** (the release of 11 Dec) never finishes compiling `gpu/matvec_rows.vx`; 8b955de6e and later main take
  under a second.
- **Main of 18 Dec** (c9109a8f2) needs `pub` on what glm-vx's files share (vx-lang/Vx#5349 and #5388, from 15 Dec)
  and `ensures atomic(t)` on `tp_all_reduce` (#5272): thousands of changes, for a later upgrade.
- **a450a22f9** is the last commit before #5349. It has both leak fixes and compiles everything.

## The runs (`jvxup.sh`, then `jfix.sh`)

- **Box:** one NVIDIA H200, driver 580.196.07, Nebius gpu-h200-sxm 1gpu-16vcpu-200gb, eu-north1, image
  ubuntu24.04-cuda13.0. 16:03–17:05 UTC, preempted once at 16:21 (the job resumed); about $2.50.
- **Toolchains:** 8b955de6e's bundle, and a450a22f9's built on the box by `scripts/pod_build_bundle.sh` (vxc
  must link the box's glibc 2.39).
- **Kernels:** the dev box's builds with ptxas 13.1 (8b955de6e's, and a450a22f9's). The host programs were built
  on the box with each toolchain.
- **Model:** for glm_decode, the 12-layer proxy of one GLM-5.3 TP8 rank with its MTP layer, random weights
  (`../2026-12-11-h200-ptx-vs-vx/write_rank_proxy.py --layers 12 --mtp`). For glm-vx-serve, the 4-layer FP8 proxy
  (`validation/write_proxy.py --layers 4`).
- **Runs:** the five of 11 Dec, each under `nsys --cuda-graph-trace=node`, with `--prefill-rows 2048
  --prefill-attention mla_tc --prefill-wk bf16 --prefill-embed device`:
  - d8f16: an 8k prompt and 64 greedy steps;
  - d8vx16: the same with `--moe-mma vx16`;
  - d30f16: a 30k prompt;
  - b16: `--batch 16`, 16 prompts of 8k;
  - mtp3: `--mtp 3`.

  Each build ran twice, in the order 8b955de6e, a450a22f9, then the reverse. `jfix.sh` reran d8f16, b16 and mtp3
  with the three fixed kernels, again alternating.
- **Times:** each kernel's median over its launches (`kstats.py`), the median of the two runs.

## Files

- `setup-vxup.sh`, `jvxup.sh`, `jfix.sh`: the box's setup and the two jobs. `kstats.py`: each kernel's launches
  and median in an nsys trace.
- `runs/jvxup.log`, `runs/jfix.log`: each step, with the bit comparisons.
- `runs/<run>-<build>-<rep>/`: `kstats.txt` and glm_decode's `log.txt`. The builds: `8b95`, `a450` (glm-vx as it
  stood), and `a450fix` (with the three fixes).
- `runs/kernels-a450.txt`, `runs/kernels-a450-fixed.txt`: the kernel-by-kernel comparisons.
- `runs/serve/`: compare_serve.py's output and each server's `/health`.
- `runs/hw-*.log`: the hardware tests' summaries.
