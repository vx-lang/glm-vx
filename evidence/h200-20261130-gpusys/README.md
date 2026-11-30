# gpu_sys on one H200: kernels launched from Vx, against the Python launchers (#71, step 2)

This ran on 2026-11-30 on a single Nebius H200 (gpu-h200-sxm, 1gpu-16vcpu-200gb; driver 580.196.07, CUDA 13.0), with
Vx main 8b955de6e built on the box. The job script is `jgpusys.sh`, and the check is `host/check_gpu_sys.py`.

**The program.** `host/build/gpu_sys_check` is Vx only. It uses `host/gpu_sys` for the CUDA driver (the primary
context, memory, a stream, events, a graph) and:
1. calls `scale` and `fp8_matvec_cvt_tiles` directly, as Vx functions, on the gpu_sys stream;
2. launches `fp8_matvec_cvt_tiles` again from gpu/build/spawn's PTX, which carries `.maxnreg 96` (build.py's
   register budget, which a direct call does not get). The kernel used 80 registers a thread;
3. captures all three launches into one CUDA graph and replays it 20 times.

**The comparison.** `check_gpu_sys.py` writes the inputs, runs the program, then launches the same kernels on the
same inputs with gpu/spawn/launch.py (`SpawnKernel`, the PTX) and gpu/spawn/vx_launch.py (`VxKernel`, Vx's library).

**Result** (`gpusys-check.log`, `result.json`): all bit-identical.
- **`scale`** (100003 values): Vx direct = Vx graph = `SpawnKernel` = `VxKernel` = NumPy's `x * alpha`.
- **`fp8_matvec_cvt_tiles`** (o_proj's shape on one rank, 2048 × 6144): Vx direct, Vx direct in the graph,
  `VxKernel`, Vx's PTX launch, Vx's PTX launch in the graph, and `SpawnKernel` each equal the `_ref` build's bits.
- **The graph holds 3 nodes.** Right bytes from a replay alone would not show that Vx's runtime launched the
  direct calls on the gpu_sys stream: a launch on any other stream is not recorded. It runs at once during the
  capture and writes the same bytes (or, on the legacy stream, breaks the capture). Only a launch on the capturing
  stream becomes a node. The graph's outputs are buffers of their own,
  filled with NaN bits before the capture.

**Two runs.** The first (`jgpusys-1.log`, `gpusys-check-1.log`) had every bit comparison and no node count. The
node count was added for the second (`jgpusys.log`, `gpusys-check.log`), which passed too.

**The trees.** The job unpacked the branch's `host/` into the box's copy of main d2cca80. Its kernels, launchers and
runtime (gpu/spawn's build.py, build.sh, launch.py, vx_launch.py, scale.vx, fp8_matvec_cvt_tiles.vx and their
helpers, gpu/runtime.py) are the same as this branch's base 4e4dc49. After the second run, only comments and docs
in `host/` changed (the Vx#4348 link and the node count's description).

The 20-replay time in the log is not a measurement: no warm-up and one run.
