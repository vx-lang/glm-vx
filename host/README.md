# The Vx host (#71)

#71 takes Python off the serving path. This folder is the Vx host that replaced it:
- **gpu_sys** (step 2): the GPU as safe Vx values; this page;
- **glm_decode** (steps 3 and 4): the model on one GPU or eight; [decode/README.md](decode/README.md);
- **glm_serve** and **proc_sys** (steps 5 and 6): the engine, `build/glm-vx-serve`, the README's serving
  command; [serve/README.md](serve/README.md).

## The design

The host calls each kernel's Vx function (`glm_vx_spawn_*` in gpu/spawn) directly. Vx's runtime
launches it on the stream that gpu_sys sets with Vx's `vx_cuda_set_stream`. gpu_sys binds only what
that leaves:
- the primary context, which Vx's runtime also uses;
- device memory, streams, events and CUDA graphs;
- tensor maps, Vx's peer buffers, and cuBLASLt's bfloat16 and block-FP8 matmuls.

gpu_sys also launches a PTX file itself (`Gpu::load_kernel`, cuLaunchKernelEx) for two kinds of
kernel that a direct call cannot launch as built:
- the `// spawn-maxnreg` kernels: build_kernel.sh adds their register budget to the PTX after vxc writes
  it, and a direct call launches vxc's image without it (vx-lang/Vx#3463);
- fp8_gemm's kernels: they are built with `machine-sm90a.vx` (wgmma, TMA), and a program is built
  with one machine file.

A PTX launch checks less than a direct call: the number of arguments and each tensor's size, not
the element types or the kernel's preconditions.

**Files.**
- `gpu_sys/cuda.vx` and `gpu_sys/cublaslt.vx` hold the CUDA driver and cuBLASLt functions.
  `gpu_sys/gpu.vx` wraps them in safe `pub` types:
  - `Gpu`: the primary context;
  - `DeviceMemory`: freed on drop, with views for a kernel's tensors, and uploads from a mapped file (a range, or
    rows of one apart: a column slice, in one cuMemcpy2D);
  - `Stream` and `Stream::for_vx`;
  - `Event` and `Graph`;
  - `Kernel` and `KernelArgs`, for the PTX path (a tensor of device memory, or of any rank's part of a
    peer buffer);
  - `MatrixTiles` and `TensorMaps` (cuTensorMapEncodeTiled);
  - `PeerBuffer`, Vx's memory that every rank of a job addresses;
  - `Bf16Matmul`, gpu/cublaslt.py's bfloat16 matmul;
  - `LtMatmul`, gpu/cublaslt.py's block-FP8 matmul and its bfloat16 one on a workspace the caller keeps, as
    gpu/resident.py's prefill shares one between its matmuls (host/glm_decode's prefill).
- `glm_host/fp8_gemm.vx`: gpu/fp8_gemm.py's FP8GEMM and FP8GroupedGEMM (plan, tensor maps,
  launches) on gpu_sys.
- `gpu_sys` is the only trusted code. `glm_host` and `gpu_sys_check` are built with
  `--no-trusted-code`, so they use only gpu_sys's `pub` functions. Each gpu_sys type that holds a
  handle has an `invariant`, so only its own file can build it or change its fields.

**Graph lifetimes.** A CUDA graph keeps using the memory, kernels and events it was captured with.
The values that one `Gpu::primary` makes share a state. While a graph of them lives, or a capture
of them runs, dropping one only queues its free, and the last graph to drop does the queued frees.
So a replay never uses freed memory. A use on a capturing stream of another `Gpu` value's memory or
kernel is refused, since that graph would not hold its free back: `fill_words`, `copy_from`, a PTX
launch and `Bf16Matmul::run` (and `LtMatmul`'s runs) return an error, and a view for a direct call stops the program.
Limits:
- one capture of a `Gpu` value's values at a time, on one stream;
- a view taken before a capture and used in it is not checked;
- peer buffers live until std::collective's `leave_job`, which frees them all as a barrier of the
  ranks, so `leave_job` must wait until no graph that uses them lives.

**Not bound.**
- **IPC:** `cuIpcOpenMemHandle_v2` and `cuIpcOpenEventHandle` take a 64-byte handle by value, which
  Vx passes in registers, not as the C ABI says (vx-lang/Vx#4339). Memory shared between ranks
  comes from Vx's peer buffers instead, which open the handles in C++.
- **8- and 16-bit arguments:** Vx passes them without extending them to 32 bits
  (vx-lang/Vx#4348), so no binding takes one. That is why gpu_sys uses `cuMemsetD32Async`, not
  `cuMemsetD8Async`.

## The checks (step 2)

`gpu_sys_check MODE` runs each check from Vx with no Python, and `check_gpu_sys.py` compares it with
the Python host on the same inputs:
- **direct:** scale and fp8_matvec_cvt_tiles by direct calls on a gpu_sys stream, fp8_matvec_cvt_tiles
  again from its PTX with `.maxnreg 96`, and one CUDA graph of the three. Bits against
  gpu/spawn/launch.py, vx_launch.py, NumPy and the `_ref` build. The graph must hold 3 nodes: a
  direct call that Vx's runtime launched on any stream but the capturing one would run at once
  instead of becoming a node. `--device N` runs it on device N's primary context: Vx up to
  8b955de6e launches a direct call on device 0 whatever the calling thread's GPU (vx-lang/Vx#4424),
  which is why glm_decode calls kernels directly only at rank 0.
- **lifetimes:** memory dropped after a capture stays allocated while its graph lives, the replay
  works, and the graph's drop frees it (cuPointerGetAttribute). A graph of a PTX launch replays
  after its `Kernel` drops. Another `Gpu` value's memory and kernel are refused in a capture.
- **mixed-view:** a view of another `Gpu` value's memory in a capture stops the program.
- **fp8-gemm:** glm_host's dense GEMMs (one split, and a split K with fp8_gemm_reduce) and the
  grouped GEMMs of the prompt's routed experts on one of 8 ranks (gate and down, 257 experts).
  Bits and plans against gpu/fp8_gemm.py.
- **peer:** a one-rank job's peer buffer is zeroed, and a direct call writes it. A job of more ranks
  needs as many GPUs (step 4).
- **bf16-matmul:** two of the prompt's BF16 Linears (the router's gate, the indexer's weights_proj)
  against gpu/cublaslt.py on the same libcublasLt.

Without a GPU, `--static-only` checks that the manifests say what the checks pass, and that the
program carries build_kernel.sh's kernels.

```sh
# on the GPU box, from the repo root, with the pod toolchain's env.sh sourced
bash gpu/spawn/build.sh                 # VX_DISPATCH_LIB set: the PTX, manifests and libraries
bash gpu/spawn/fp8_gemm/build.sh        # fp8_gemm's PTX and manifests
bash host/build.sh                      # host/build/gpu_sys_check
python host/check_gpu_sys.py --work /tmp/gpu-sys-check
```

`host/build.sh` writes the package glm_kernels from the kernels' sources. It pastes the
`// spawn-include:` and `// spawn-variant: -` helpers once each, as build_kernel.sh does for one kernel.
Vx's `import` does not follow those comments. It links the libcublasLt that gpu/cublaslt.py loads
(`CUBLASLT_LIB` overrides it). The peer check needs Vx's collectives to find libnccl.so.2
(`VX_NCCL_LIB`).
