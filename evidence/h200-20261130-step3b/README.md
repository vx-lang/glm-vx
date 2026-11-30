# Direct Vx calls in the decode engine, and its step time against ResidentGLM's, on one H200 (#71, step 3)

This ran on 2026-11-30 on a single Nebius H200 (gpu-h200-sxm, 1gpu-16vcpu-200gb; driver 580.196.07, CUDA 13.0,
1980 MHz), with Vx main 8b955de6e built on the box. The job script is `jstep3b.sh`. The tree that ran is this
branch's, file for file. Its `gpu/` is the same as in `evidence/h200-20261130-step3`'s run, so the job reused that
run's kernel build. It also checked against that run's Python references, on the same 4-layer FP8 proxy and prompts.

**What changed since that run.** 8 plain spawn kernels are now direct Vx calls on the gpu_sys stream:
- `decode_inputs`, `argmax_pair`, `bf16_matvec4` and `decode_next`;
- `fp8_matvec_cols_cvt` and `fp8_matvec_heads_cvt`;
- `kv_rows_bf16_at` and `topk_select_bitmap_at`.

The other launches stay on the PTX path:
- the 6 kernels on the path with a register budget, and the 8 hand kernels;
- `mla_flash_merge_at` and `mla_q_rope_bf16_at`, which take 3-D tensors: Vx 8b95 makes only 1-D and 2-D views of
  device memory;
- `index_scores_mma_hist_at`, whose inline PTX assembly vxc also compiles for the host, where llc aborts.

**Correctness** (`check-short.log`, `check-long.log`), with Python's RoPE table:
- short (16 + 32 tokens): the same tokens at all 48 steps, and bit-identical logits at all 48;
- long (2,100 + 32): the same tokens at all 2,132 steps, and bit-identical logits at the 40 dumped.

**The direct kernels' code is not build.py's PTX** (`check-static.log`). The program compiles on vxc's AST path,
because its flat codegen declines one host function ("a store to a nested nominal field"). So the kernels it embeds
differ from build.py's PTX in the forms of addressing and branches:
- 0 of the 8 are the same PTX, and 1 (`decode_next`) has the same sm_90 machine code under ptxas;
- each has build.py's floating-point arithmetic in the same order and no `.maxnreg`, which the static check requires;
- none of the 38 direct launches writes a tensor that overlaps another of its tensors.

The bits above are the same all the same.

**Step time** (one decode step = one graph replay):
- **Method:** after 20 untimed replays, 200 replays, each timed with CUDA events on the engine's stream. The two
  engines do this the same way.
- **Rounds:** 3 rounds per case, alternating which engine goes first. Every run is kept (`time-*`).
- **Scope:** a one-GPU diagnosis, not a served number.

| case | ResidentGLM (Python host) | glm_decode (Vx host) |
|---|---|---|
| short, from position 36 | 1.2112 ms | 1.2046 ms |
| long, from position 2,120 | 1.3413 ms | 1.3378 ms |

Each cell is the median of the 3 round medians. The rounds agree to within 0.001 ms, and each round's fastest and
slowest replays are within 1.5% of its median. Both engines replay graphs of the same kernels, so they should take
the same time. The Vx host is 0.3 to 0.5% faster; that may come from the direct kernels' different code.
