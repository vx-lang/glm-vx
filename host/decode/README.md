# One GPU's decode step from Vx (#71, step 3)

`host/build/glm_decode` runs gpu/resident.py's `device_step` with no Python. It uses the options a served rank
uses: gpu/tp_serve.py's `OPTIONS`, and the README serve command's decode options, at one rank.

- **Model folder:** read in the same process by the model reader (`reader/`, through a `Folder`). Each weight is
  uploaded from its byte range of a shard, as `ResidentGLM` uploads it:
  - FP8 codes and scales, and BF16 matrices, as stored;
  - the norms widened from BF16 to f32;
  - the routed experts, and the shared one last, stacked.
- **Kernels:** the same ones as Python, from gpu/build's PTX through `gpu_sys`:
  - each gpu/spawn kernel with its manifest's parameters and launch shape, as `SpawnKernel` does;
  - each hand kernel of `kernels.ptx` with device pointers, as `gpu/runtime.py`'s `Kernel` does.
- **Step:** decode_inputs, then each layer (MLA with the indexer's top-k past `index_topk` tokens, the dense MLP or
  the experts), the final norm, lm_head, argmax_pair and decode_next. A step's graph is keyed as `_replay` keys
  it: run eagerly the first time, captured the second, replayed after. The token comes back through an async copy
  into page-locked memory.

The packages are:
- `gpu_sys`: trusted, the CUDA driver calls;
- `glm_decode` (host/glm_decode), `reader` and `front` (its JSON parser): built with `--no-trusted-code`.

`build/glm_decode-audit.txt` lists the trusted code: only `gpu_sys`'s, and Vx's `core` and `std`.

```
bash gpu/build.sh && bash gpu/spawn/build.sh       # gpu/build: the PTX and manifests
bash host/decode/build.sh                          # host/build/glm_decode
```

## The checks

**No GPU** (`--static`):
1. `record_launches.py` runs `ResidentGLM` on a recording context and writes every launch of two steps, one at
   position 5 and one at 3000, with its arguments by buffer name.
2. `glm_decode --dry-run` writes its own launches, buffers and weight plan for the same steps.
3. `check_decode.py --static` compares them:
   - every launch: the kernel, grid, block, shared memory and each argument;
   - every buffer's size and first contents;
   - every weight's bytes, hashed from the shards.

```
python host/decode/record_launches.py --checkpoint PROXY --layers 4 --out launches.json
host/build/glm_decode PROXY gpu/build DRY --dry-run --positions 5,3000
python host/decode/check_decode.py --static --trace launches.json --dry DRY --checkpoint PROXY
```

**One GPU** (`--gpu`): `reference.py` runs `ResidentGLM` (`tp_serve.build_rank` at one rank) on a prompt, one
`device_step` a token, then N greedy steps. `glm_decode --prompt` does the same. Every step must choose the same
token, with bit-identical logits.

```
python host/decode/reference.py --checkpoint PROXY --layers 4 --prompt P.txt --generate 32 --out PY
host/build/glm_decode PROXY gpu/build VX --prompt P.txt --generate 32 --rope-table PY/rope-py.bin
python host/decode/check_decode.py --gpu --vx VX --py PY
```

**decode_inputs' table.** Its cosines and sines come from the host:
- `ResidentGLM` computes them with numpy's float32 `power`, `cos` and `sin`, which are not correctly rounded.
- The engine uses Vx's, which are correctly rounded (LLVM libc).

On the 4-layer proxy, 57,763 of the table's 278,528 words differ, by at most 2.4e-4. Every step buffer is the
same. So `--rope-table` gives the engine Python's table, for the bit-for-bit check. Without it, the engine uses its
own table, and the check reports how far apart the two runs end up.
