## Each kernel as its hand-written PTX version and as its Vx version

Median launch time in µs (the median of the two runs' medians); the ratio is Vx / PTX (below 1: Vx faster).

| Kernel | What had PTX | Run | Launches a run | PTX (allptx) | main | Vx (allvx) | Vx / PTX | main / PTX |
|---|---|---|---|---|---|---|---|---|
| `index_scores_mma_hist_at` | decode: indexer scores + top-k bins (warp body; %laneid) | d8f16 | 325 | 5.20 | 5.22 | 5.22 | **1.004** | 1.004 |
| `index_scores_mma_hist_at` | decode: indexer scores + top-k bins (warp body; %laneid) | d30f16 | 325 | 9.54 | 9.55 | 9.73 | **1.020** | 1.002 |
| `index_q_bf16_at` | prefill: indexer q to bf16 (one load + convert) | d8f16 | 30 | 10.73 | 10.73 | 10.72 | **0.999** | 1.000 |
| `index_q_bf16_at` | prefill: indexer q to bf16 (one load + convert) | d30f16 | 140 | 8.38 | 8.38 | 8.40 | **1.002** | 1.000 |
| `index_scores_chunk_at` | prefill: a chunk's indexer scores (warp body, copy, %laneid) | d8f16 | 15 | 370.69 | 319.26 | 319.50 | **0.862** | 0.861 |
| `index_scores_chunk_at` | prefill: a chunk's indexer scores (warp body, copy, %laneid) | d30f16 | 70 | 1073.57 | 1027.80 | 1027.65 | **0.957** | 0.957 |
| `fp8_gemm_grouped_m64` | prefill: routed experts FP8 GEMM (TMA/mbarrier helpers, wgmma) | d8f16 | 108 | 157.13 | 157.10 | 157.38 | **1.002** | 1.000 |
| `fp8_gemm_grouped_m64` | prefill: routed experts FP8 GEMM (TMA/mbarrier helpers, wgmma) | d30f16 | 405 | 160.66 | 160.55 | 160.75 | **1.001** | 0.999 |
| `fp8_gemm_grouped_loop_m64` | batched decode: routed experts FP8 GEMM (same helpers) | b16 | 432 | 56.20 | 54.52 | 57.56 | **1.024** | 0.970 |
| `index_scores_mma_hist_slots_at` | batched decode: indexer scores (warp body) | b16 | 120 | 28.46 | 28.51 | 29.57 | **1.039** | 1.002 |
| `index_scores_mma_hist_rows_at` | MTP verify: indexer scores (warp body) | mtp3 | 315 | 7.33 | 7.36 | 7.58 | **1.034** | 1.004 |
| `fp8_moe_vxmm16_down_at` | decode --moe-mma vx16: MoE down, routing helper | d8vx16 | 585 | 7.20 | 7.20 | 7.25 | **1.006** | 1.000 |

## The MoE down projection: inline-PTX kernel against plain-Vx kernel (in the decode step)

- build allptx: fp8_moe_mma16_down_at 9.32 µs (585 launches), fp8_moe_vxmm16_down_at 7.20 µs; ratio 0.772
- build main: fp8_moe_mma16_down_at 9.32 µs (585 launches), fp8_moe_vxmm16_down_at 7.20 µs; ratio 0.772
- build allvx: fp8_moe_mma16_down_at 9.34 µs (585 launches), fp8_moe_vxmm16_down_at 7.25 µs; ratio 0.776

## Noise floor: kernels that are the same PTX in all three builds

- d8f16: 40 kernels (≥ 20 launches, ≥ 2 µs): median spread 0.23%, largest 1.23% (splitKreduce_kernel: 2.46, 2.43, 2.43 µs)
- d8vx16: 40 kernels (≥ 20 launches, ≥ 2 µs): median spread 0.31%, largest 2.30% (vx_npu_kernel_3: 4.37, 4.35, 4.45 µs)
- d30f16: 45 kernels (≥ 20 launches, ≥ 2 µs): median spread 0.20%, largest 2.52% (splitKreduce_kernel: 2.45, 2.38, 2.43 µs)
- b16: 51 kernels (≥ 20 launches, ≥ 2 µs): median spread 0.18%, largest 1.11% (glm_vx_spawn_router_topk_rows: 14.38, 14.54, 14.40 µs)
- mtp3: 52 kernels (≥ 20 launches, ≥ 2 µs): median spread 0.21%, largest 1.56% (nvjet_sm90_tss_256x128_64x4_1x2_h_bz_coopA_TNT: 24.67, 24.75, 25.05 µs)

## Whole runs: the sum of all kernel time (ms), each build

- d8f16: allptx 320.2/320.3; main 319.9/319.8; allvx 319.9/319.6
- d8vx16: allptx 316.4/316.3; main 316.0/316.0; allvx 316.1/316.1
- d30f16: allptx 1011.2/1009.2; main 1008.8/1006.4; allvx 1008.7/1006.5
- b16: allptx 3370.9/3361.6; main 3364.1/3354.5; allvx 3355.5/3356.4
- mtp3: allptx 712.1/712.0; main 711.6/711.0; allvx 711.2/711.3
