# The Vx host (#71)

#71 takes Python off the serving path. This folder starts the Vx host that will replace it, with
**gpu_sys** (step 2): the GPU as safe Vx values.

## The design

The host calls each kernel's Vx function (`glm_vx_spawn_*` in gpu/spawn) directly. Vx's runtime
launches it on the stream that gpu_sys sets with Vx's `vx_cuda_set_stream`. gpu_sys binds only what
that leaves:
- the primary context, which Vx's runtime also uses;
- device memory, streams, events and CUDA graphs.

For a kernel whose PTX build.py edits after vxc writes it, gpu_sys also launches the PTX file
itself (`Gpu::load_kernel`, cuLaunchKernelEx). A direct call would launch vxc's image without the
edit. These kernels are:
- the `// spawn-maxnreg` kernels, which carry a register budget;
- fp8_gemm, which has a raised `.version`.

Vx has no way yet to state either edit in the source.

**Files.**
- `gpu_sys/cuda.vx` holds the CUDA driver functions. `gpu_sys/gpu.vx` wraps them in safe `pub` types:
  - `Gpu`: the primary context;
  - `DeviceMemory`: freed on drop, with views for a kernel's tensors;
  - `Stream` and `Stream::for_vx`;
  - `Event` and `Graph`;
  - `Kernel` and `KernelArgs`, for the PTX path.
- `gpu_sys` is trusted code. `gpu_sys_check` is built with `--no-trusted-code gpu_sys_check`, so it
  uses only those `pub` functions.

**Not bound yet.**
- **IPC:** `cuIpcOpenMemHandle_v2` and `cuIpcOpenEventHandle` take a 64-byte handle by value, which
  Vx passes in registers, not as the C ABI says (vx-lang/Vx#4339).
- **8- and 16-bit arguments:** Vx passes them without extending them to 32 bits, so no binding takes
  one. That is why gpu_sys uses `cuMemsetD32Async`, not `cuMemsetD8Async`.

## The check (step 2)

`gpu_sys_check` runs two kernels from Vx with no Python:
1. It calls scale and fp8_matvec_cvt_tiles directly, on a gpu_sys stream.
2. It runs fp8_matvec_cvt_tiles again from gpu/build/spawn's PTX, which carries `.maxnreg 96`.
3. It captures all three launches into one CUDA graph and replays it. The graph must hold 3
   nodes: a direct call that Vx's runtime launched on any stream but the capturing one would run
   at once instead of becoming a node.

`check_gpu_sys.py` then launches the same kernels on the same inputs with gpu/spawn/launch.py and
vx_launch.py, and compares the bits. Without a GPU, `--static-only` checks two things:
- the manifests say what check.vx passes;
- the program carries build.py's kernels.

```sh
# on the GPU box, from the repo root, with the pod toolchain's env.sh sourced
bash gpu/spawn/build.sh                 # VX_DISPATCH_LIB set: the PTX, manifests and libraries
bash host/build.sh                      # host/build/gpu_sys_check
python host/check_gpu_sys.py --work /tmp/gpu-sys-check
```

`host/build.sh` writes the package glm_kernels from the kernels' sources. It pastes the
`// spawn-include:` and `// spawn-variant: -` helpers once each, as build.py does for one kernel.
Vx's `import` does not follow those comments.
