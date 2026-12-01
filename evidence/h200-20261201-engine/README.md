# glm-vx-serve on 8 H200s: the Python engine's replies with no Python (#71, steps 5 and 6)

This ran on 2026-12-01, 18:06-18:42Z, on one Nebius 8x H200 node in eu-north1 (gpu-h200-sxm, 8gpu-128vcpu-1600gb,
preemptible; driver 580.196.07, CUDA 13.0; every GPU pair NV18). Everything was built with Vx main 8b955de6e, from
branch vx-engine at 18f5166. The model is the 4-layer FP8 proxy (`validation/write_proxy.py --layers 4`), written
on the box.

`setup.sh` set the box up. `jengine.sh` built the tree and started two servers on the same GPUs, each through
`front/build/glm-vx-front` with the GLM tokenizer:
- the Python engine: `python -m glm_vx.server --backend vx-gpu-resident --front ...`, with the README's
  `--tp-option`s;
- `host/build/glm-vx-serve`, with the same limits (`--max-context 4096 --token-budget 4200 --prefill-chunk 2048
  --prefill-rows 2048`).

Then `host/serve/compare_serve.py` sent both servers the same HTTP requests. For each prompt it sent one greedy
request, the same one streamed, and three sampled ones: temperature 0.7 with seed 1, 1.0 with 12345, and 1.3 with
2^63. All five ran with `ignore_eos` and 32 tokens. The prompts are `short.txt` (16 tokens) and `long.txt` (2,100
tokens, past the indexer's top-k). It ran first at 8 ranks, then at 1.

**Result: 10 of 10 requests the same at 8 ranks and at 1** (`jengine.log`, `engine-work/compare-tp*.log`). Each
reply has the same token ids, and the same text where the reply carries text. The replies themselves are in
`engine-work/cmp-tp*/replies-{py,vx}.json`.
- The 10 replies of a run hold 8 different token sequences, since each greedy request and its streamed copy agree.
- The Python engine gave the same tokens again when sent the requests a second time, before glm-vx-serve started
  (`engine-work/self-tp*`).
- `/health` from glm-vx-serve after each run is in `engine-work/health-tp*.json`.

Two small differences, outside the replies:
- `preloaded_weight_bytes` counts differently: at 8 ranks, 3,617,488,384 for Vx against Python's 3,610,084,800; at
  1 rank, 14,941,200,000 against 14,882,131,264. Step 4 showed the same logits bit for bit, so this is what each
  side counts, not what it uploads; not looked into yet.
- glm-vx-serve loads in 1.2 s at 8 ranks and 2.4 s at 1, against Python's 3.2 s and 10.0 s. This is one run each,
  not a measurement.

**A preemption, and what it cost.** Nebius preempted the node at 18:15:34Z, nine minutes in. It restarted at
18:20Z and the jobs resumed. The first try's proxy and `gpu/build.sh` output had been written two minutes before the
preemption, and lost writes had truncated the proxy: the Python engine refused it (`CheckpointError: out-of-bounds
offsets for model.layers.2.self_attn.o_proj.weight`). After a `tar -d` showed the repo tree whole, both were made
again (the `--- try 3` line in `jengine.log`), and then both runs passed. Also, `front/build.sh` did not look in a
pod toolchain's `lib/` for the runtime libraries. It was built by hand with `VX_RUNTIME_DIR` and `VX_SHIMS_DIR` set;
vx-engine's `front/build.sh` now uses `VX_TOOLCHAIN/lib` itself.

## Vx PR #4426 on the same node (`vx4426/`, `j4426.sh`, `j4426.log`)

[Vx #4424](https://github.com/vx-lang/Vx/issues/4424) is the bug step 4 found: Vx 8b955de6e launches a declared
GPU's spawn on device 0, whatever the calling thread's GPU. It is why glm_decode calls kernels directly only at
rank 0. [PR #4426](https://github.com/vx-lang/Vx/pull/4426) (a5a4e4a32) runs the spawn on the GPU whose context is
current.

`j4426.sh` built a toolchain bundle from a5a4e4a32 on the node. It then built `host/gpu_sys_check` with it, and with
8b955de6e as the control. It ran `host/check_gpu_sys.py` with `--device N`, which runs the `direct` check on device
N's primary context:
- scale and fp8_matvec_cvt_tiles by direct calls, which Vx's runtime launches on a gpu_sys stream, over device N's
  memory;
- one CUDA graph of both direct calls and a PTX launch;
- every result compared bit for bit with the Python host's results from device 0.

| run | vxc | device | result |
|---|---|---|---|
| ctl-d1 | 8b955de6e | 1 | stops: `[Vx CUDA] FATAL: launching vx_npu_kernel_1 (from glm_vx_spawn_scale ...) failed: CUDA_ERROR_INVALID_HANDLE` |
| ctl-d0 | 8b955de6e | 0 | direct: ok |
| fix-d1 | a5a4e4a32 | 1 | direct: ok, bit-identical, a graph of 3 nodes |
| fix-d7 | a5a4e4a32 | 7 | direct: ok, bit-identical, a graph of 3 nodes |
| fix-d0-all | a5a4e4a32 | 0 | all six modes ok: direct, lifetimes, mixed-view, fp8-gemm, peer (NCCL), bf16-matmul (cuBLASLt) |

- `static-fix.log`: the a5a4e4a32 binary's directly called kernels are build.py's (`static: ok`).
- The other runs went through a wrapper that clears `LD_LIBRARY_PATH`, so each binary loads its own toolchain's
  runtime. `ldd-fix.txt` shows a5a4e4a32's libraries in the fixed binary. Their one static failure ("0 distinct
  kernel images") is the static check reading the wrapper script, not the binary.

vx-94's code review of #4426 names two cases this check does not exercise:
- a spawn inside a `tasks` block, on a thread with no context current;
- a thread that has used `Topology::GPU[k]`.

glm-vx does neither. Each rank spawns only from the thread that made its GPU's primary context current.
