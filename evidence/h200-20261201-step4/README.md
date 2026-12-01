# glm_decode on 8 H200s: tensor-parallel decode and prefill from Vx (#71, step 4)

This ran on 2026-12-01 on one Nebius 8x H200 node (gpu-h200-sxm, 8gpu-128vcpu-1600gb; driver 580.196.07, CUDA 13.0;
every GPU pair NV18, `step4-work/topo.txt`), with Vx main 8b955de6e. The model is the 4-layer FP8 proxy
(`validation/write_proxy.py --layers 4`, seed 0: GLM-5.3's geometry, 3 dense layers and 1 MoE layer, random
weights), written on the box. Its three shards have the same sha256 as the dev box's, where the static checks ran.

`setup.sh` set the box up; `jstep4.sh` built the tree and ran each check; `jstep4b.sh` ran the multi-rank checks
again after the fix below. Each check runs the same prompt on both engines and compares them with
`host/decode/check_decode.py --gpu`:
- one GPU: `host/decode/reference.py` (ResidentGLM) and `host/build/glm_decode` on GPU 0. Every step must choose
  the same token, with bit-identical logits.
- N ranks: `reference.py --ranks N` (gpu/tp_serve.start, one-shot sums) and `host/decode/ranks.sh N` (glm_decode
  `--rank r --ranks N`, rank r on GPU r). Every rank must choose Python's tokens, and rank 0's vocabulary rows of
  the logits must be bit-identical.

The prompts are `short.txt` (16 tokens) and `long.txt` (2,100 tokens, past the indexer's top-k at 2,048). Each run
generates 32 tokens. A prefill run prefills every prompt token but the last in chunks of up to R rows, then steps.

**Result:** all 12 checks pass (`jstep4.log`, `jstep4b.log`, `step4-work/check*-*.log`).

| check | ranks | prompt | prefill rows | steps | result |
|---|---|---|---|---|---|
| t8-decode-short | 8 | short | none | 48 | same tokens on all 8, logits bit-identical |
| t8-prefill-long-2048 | 8 | long | 2048 | 33 | same tokens on all 8, logits bit-identical |
| t8-prefill-short-4 | 8 | short | 4 | 33 | same tokens on all 8, logits bit-identical |
| t8-decode-long | 8 | long | none | 2,132 (logits of the last 40) | same tokens on all 8, logits bit-identical |
| t2-decode-short | 2 | short | none | 48 | same tokens on both, logits bit-identical |
| 1-prefill-long-2048 | 1 | long | 2048 | 33 | same tokens, logits bit-identical |
| 1-prefill-long-512 | 1 | long | 512 | 33 | same tokens, logits bit-identical |
| 1-prefill-short-4 | 1 | short | 4 | 33 | same tokens, logits bit-identical |
| 1-decode-short | 1 | short | none | 48 | same tokens, logits bit-identical |
| 1-decode-long | 1 | long | none | 2,132 (logits of the last 40) | same tokens, logits bit-identical |

The two one-GPU checks that `jstep4b.sh` repeated with the fix (1-decode-short, 1-prefill-long-2048) pass again.
The one-GPU prefill checks are the first GPU run of `--prefill-rows` (vx-prefill).

**Found here, and fixed:** in `jstep4.sh`, every multi-rank run stopped on ranks 1..N-1 at the first direct call:
`[Vx CUDA] FATAL: launching vx_npu_kernel_7 (from glm_vx_spawn_decode_inputs ...) failed:
CUDA_ERROR_INVALID_HANDLE`. Vx 8b95's runtime takes a declared nvptx64 `Topology` (machine-sm90.vx's `Device`) for
`Topology::GPU[0]` (src/arch.rs `device_dispatch_id`), and its dispatch calls `cudaSetDevice(0)` before each launch
(runtime/cuda_dispatch.cpp `select_device`). So on GPU r it loads the kernel in GPU 0's context and launches it on
GPU r's stream. Since the fix, ranks 1..N-1 launch the 8 direct kernels from build.py's PTX through gpu_sys; rank 0
still calls them. `jstep4b.sh` ran the fixed tree (`build-host2.log`), reusing jstep4.sh's Python outputs, which
the fix does not touch.

The logit dumps (`*.bin`) stayed on the box, which has since been deleted; the checks compared them there.
