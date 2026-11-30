# One GPU's decode step from Vx, against gpu/resident.py on one H200 (#71, step 3)

This ran on 2026-11-30 on a single Nebius H200 (gpu-h200-sxm, 1gpu-16vcpu-200gb; driver 580.196.07, CUDA 13.0), with
Vx main 8b955de6e built on the box. The job script is `jstep3.sh`. It unpacked this branch's tree, built the kernels
and `host/build/glm_decode` on the box, and ran everything below. The tree that ran is this branch's, file for file.

**Checkpoint.** The 4-layer FP8 GLM-5.3 proxy from `validation/write_proxy.py --format fp8 --layers 4`: GLM-5.3's
geometry, with 3 dense layers and 1 MoE layer, and random weights. The engine uploaded 14,882,131,264 weight bytes.

**The two engines.**
- **Python:** `host/decode/reference.py` builds `ResidentGLM` as `gpu/tp_serve.py` does at one rank, with the serving
  options. It feeds the prompt one `device_step` per token, then generates greedily.
- **Vx:** `glm_decode` reads the folder with the reader's package and uploads the weights as `ResidentGLM` lays them
  out. It then runs the same launches, eagerly first, then as CUDA graphs keyed as `_replay`'s. The token and position
  stay on the device, and the token comes back by an async copy into page-locked memory. It feeds the prompt the same
  way, one step per token.

**Cases.** Each prompt is followed by 32 greedy tokens (`short.txt`, `long.txt`):
- short: 16 tokens, so 48 steps;
- long: 2,100 tokens, so 2,132 steps. From position 2,048 the indexer's scores and top-k run.

**Result with Python's RoPE table** (`check-*-pyrope.log`):
| case | tokens | logits (154,880 a step) |
|---|---|---|
| short | the same at all 48 steps (position, input, chosen) | bit-identical at all 48 steps |
| long | the same at all 2,132 steps | bit-identical at the 40 steps dumped (from position 2,092) |

The Vx engine made 138 kernel launches in the short run and 312 in the long one: the eager steps and one capture for
each graph key. Every other step was one graph replay (`launches-live-vx.txt`). The static check (`check-static.log`)
also passes on the box: the engine's dry run at positions 5 and 3,000 makes the same 156 launches as `ResidentGLM`'s
recorded trace (`launches-py.json`), with the same grids, buffers, offsets and scalars.

**Result with the engine's own RoPE table** (`check-*-own.log`, expected to differ). Python makes the cos/sin table
with numpy's float32 `power`, `cos` and `sin`, which are not correctly rounded. The engine's are. The tables differ
in 57,763 of 278,528 words, by at most 2.4e-4 (`dry/rope-differ.txt`). With its own table:
- short: the same tokens, and logits within 0.0026;
- long: the logits are within 0.0022, but one greedy choice inside the prompt differs, at step 49. The proxy's
  weights are random, so its top logits are close, and a change in the last bits can swap them.

The logit dumps (about 55 MB) and the RoPE table stay on the box. The token files, launch lists and logs are here.
