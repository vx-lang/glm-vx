# gpu_sys on one H200: graph lifetimes, fp8_gemm, peer buffers and cuBLASLt from Vx (#71, step 2)

This ran on 2026-11-30 on a single Nebius H200 (gpu-h200-sxm, 1gpu-16vcpu-200gb; driver 580.196.07, CUDA 13.0), with
Vx main 8b955de6e built on the box. The job script is `jgpusys2.sh`, and the check is `host/check_gpu_sys.py`, which
runs `host/build/gpu_sys_check` in six modes and compares each with the Python host. The `host/` that ran is this
branch's, byte for byte.

**Result** (`gpusys2-check.log`, `result.json`): all six modes pass.

- **direct**: #75's check again. `scale` and `fp8_matvec_cvt_tiles`, called from Vx directly, from the PTX with
  `.maxnreg 96`, and in a CUDA graph of 3 nodes, all equal `SpawnKernel`, `VxKernel` and the reference bit for bit.
- **lifetimes**:
  - a 64 MiB buffer dropped while its graph lives stays allocated, and a replay after the drop works;
  - it is freed when the graph drops: free device memory rises by exactly 64 MiB;
  - a replay after the `Kernel` drops gives the right values in all 16,777,216 elements;
  - inside a capture, another `Gpu` value's memory in `fill_words`, its memory in a PTX launch, and its kernel are
    each refused, and the capture records 0 nodes.
- **mixed-view**: a tensor view of another `Gpu` value's memory, taken inside a capture, stops the program with
  gpu_sys's message, as it must (a view has no error to return).
- **fp8-gemm**: fp8_gemm launched from Vx (`host/glm_host/fp8_gemm.vx`) with TMA tensor maps encoded by gpu_sys,
  against Python's `FP8GEMM` and `FP8GroupedGEMM` on the same inputs:
  - dense: d1 (m 200, n 6144, k 2048, f32 out, 1 split) and d2 (m 16, n 2048, k 6144, bf16 out, 8 splits with the
    split-K reduce);
  - grouped, 257 experts and 1152 rows as the served prefill runs them: g1 (n 256, k 6144) and g2 (n 6144, k 256,
    bf16 out);
  - every output and both tile tables are bit-identical, and the plans are the same.
- **peer**: one rank of Vx's collectives (`join_job`). The peer buffer comes back zeroed, a direct kernel call
  writes its part correctly, and the job is left. Sharing it across ranks needs 2+ GPUs (step 4).
- **bf16-matmul**: cuBLASLt 130101 (13.1.1), bound from Vx with no C shim. Two BF16 prefill shapes, b1
  (m 61 padded to 64, n 256, k 6144) and b2 (m 128, n 32, k 6144), are bit-identical to `gpu/cublaslt.py`'s.

**The trees.** The job unpacked the branch's `host/` into the box's copy of main d2cca80. Every `gpu/` file the
checks use is the same in d2cca80 and this branch's base 1abafbb.
