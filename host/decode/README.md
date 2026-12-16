# One GPU's decode step from Vx (#71, step 3)

`host/build/glm_decode` runs gpu/resident.py's `device_step` with no Python. It uses the options a served rank
uses: gpu/tp_serve.py's `OPTIONS`, and the README serve command's decode options, at one rank.

- **Model folder:** read in the same process by the model reader (`reader/`, through a `Folder`). Each weight is
  uploaded from its byte range of a shard, as `ResidentGLM` uploads it:
  - FP8 codes and scales, and BF16 matrices, as stored;
  - the norms widened from BF16 to f32;
  - the routed experts, and the shared one last, stacked.
- **Kernels:** the same ones as Python, launched two ways:
  - **directly, as Vx functions** (`glm_decode/direct.vx`): 8 gpu/spawn kernels, which Vx's runtime launches on the
    engine's stream from the image vxc built into the program. Their types and `&mut`s are the kernels' own
    signatures. Their views come from gpu_sys's `Views`, which refuses a written view that overlaps another view of
    the call. `build.sh` pastes them into the package `glm_kernels` as gpu/spawn/build_kernel.sh pastes one kernel:
    decode_inputs, argmax_pair, bf16_matvec4, decode_next, fp8_matvec_cols_cvt, fp8_matvec_heads_cvt,
    kv_rows_bf16_at, topk_select_bitmap_at;
  - **from gpu/build's PTX through `gpu_sys`**, each with its manifest's parameters and launch shape, as
    `SpawnKernel` does, or with device pointers, as `gpu/runtime.py`'s `Kernel` does:
    - the 6 kernels with a `// spawn-maxnreg` budget, which a direct call would drop (vx-lang/Vx#3463);
    - mla_flash_merge_at and mla_q_rope_bf16_at, whose tensors have three dimensions: Vx 8b95 makes views of device
      memory with one or two;
    - index_mma/index_scores_mma_hist_at, whose PTX inline assembly vxc would also compile for the host, where llc
      aborts on it;
    - the 8 hand kernels of `kernels.ptx`.

  The program is compiled at vxc's default `-O` and with topk_select_bitmap_at's `// spawn-vxc` flag
  (`-fweak-relaxed-atomics`), as build_kernel.sh compiles each direct kernel: the device image follows both, and it must be
  build_kernel.sh's PTX. The static check shows that it is.
- **Step:** decode_inputs, then each layer (MLA with the indexer's top-k past `index_topk` tokens, the dense MLP or
  the experts), the final norm, lm_head, argmax_pair and decode_next. A step's graph is keyed as `_replay` keys
  it: run eagerly the first time, captured the second, replayed after. The token comes back through an async copy
  into page-locked memory.

The packages are:
- `gpu_sys`: trusted, the CUDA driver and cuBLASLt calls;
- `glm_kernels` (build/decode_kernels): the directly called kernels, pasted with their device helpers;
- `glm_decode` (host/glm_decode), `reader` and `front` (its JSON parser): built with `--no-trusted-code`.

`build/glm_decode-audit.txt` lists the trusted code: `gpu_sys`'s; in `glm_kernels`, the device helpers of
gpu/spawn's `device.vx` and `fp8_cvt_sm90.vx` (`unsafe` and `mlir!` blocks: fma, bfloat16 and FP8 conversions), which
run on the GPU in the direct kernels; and Vx's `core` and `std`.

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
   - every launch: the kernel, grid, block, shared memory and each argument (a direct call is logged the same way);
   - every buffer's size and first contents;
   - every weight's bytes, hashed from the shards;
   - decode_inputs' table (below), bit for bit;
   - each direct kernel's code in the program (`--binary`) against build_kernel.sh's PTX, apart from names, label numbers
     and `.maxnreg`, and no `.maxnreg` on it;
   - in each direct launch, no tensor the kernel writes overlapping another of its tensors.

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
host/build/glm_decode PROXY gpu/build VX --prompt P.txt --generate 32
python host/decode/check_decode.py --gpu --vx VX --py PY
```

**decode_inputs' table.** Its cosines and sines come from the host, with float32 angles (the float32 inverse
frequencies times the position) and correctly rounded `power`, `cos` and `sin`:
- the engine uses Vx's float32 ones, which are correctly rounded (LLVM libc);
- `kernels/backend.py` computes each in float64 and rounds it once to float32. For GLM-5.3's rope, every value at
  positions below 2**20 is at least 6 float64 ulps from a float32 rounding boundary, so any float64 `cos` and `sin`
  accurate to within that give the correctly rounded bits.

So the two tables are the same bits. The static check compares them at the proxy's 4,096 positions, and they are
also the same at all 65,536 that the engine takes (`--dry-run --max-tokens 65536`). Before,
Python used numpy's float32 `power`, `cos` and `sin`, which are not correctly rounded: 57,763 of the 4-layer proxy's
278,528 words differed, by up to 2.4e-4. The H200 runs in `evidence/h200-20261130-step3` and `-step3b` were made
then, with `--rope-table PY/rope-py.bin`, which loads a table from a file (reference.py writes Python's).

## Prefill

`--prefill-rows R` prefills a prompt's tokens before its last as `ResidentSequenceModel.prefill_tokens` feeds them:
`prefill_chunk` calls of up to R tokens, under the README serve command's prefill options at one rank
(`prefill_gemm="cublaslt"`, `prefill_moe="grouped"`, `prefill_attention="mha_tc"`; `prefill_sum` sums nothing at one
rank). The decode steps then start from the prompt's last token. `glm_decode/prefill.vx`:
- **Inputs:** the chunk's embedding rows (the BF16 table's rows, widened) and each token's RoPE row and step buffer,
  uploaded.
- **Linears:** over the chunk's rows, on cuBLASLt:
  - FP8 ones: the rows quantized to e4m3 per 128 columns (`fp8_quant_groups`), then gpu_sys's `LtMatmul`
    (gpu/cublaslt.py's `Fp8BlockMatmul`);
  - the router's gate and the indexer's `weights_proj`: rounded to bfloat16 (`bf16_rows`), then its bfloat16 matmul.

  All of them share one 32 MiB workspace, as in Python.
- **Attention:** the cache rows (`kv_rows_prefill_bf16`, `index_key_rows`), then `kv_b_proj` over every cached
  latent, then `mha_prefill_tc`. Past `index_topk`, the indexer chooses each query's keys first (`iq_rows_prefill`,
  `index_q_bf16_at`, `index_scores_chunk_at` on the tensor cores, `topk_select_rows`), and `mha_prefill_sparse`
  attends to them.
- **Experts:** grouped by expert, with the shared one folded in:
  - `moe_group_*` and `fp8_quant_rows`;
  - fp8_gemm's grouped GEMM, its tensor maps made by gpu_sys;
  - `moe_combine_rows_bf16`.
- **Hand-off:** the chunk's last row goes to the decode step's inputs.

It adds two kinds of weight to the upload:
- `kv_b_proj` again as a plain Linear (decode keeps the absorb's copy);
- each of its Linears' scales as `:fp8:cublaslt-scales`. That is gpu/cublaslt.py's `pack_weight_scales` layout,
  which for GLM-5.3's widths is the stored scales.

`--prefill-attention mla_tc` (gpu/resident.py's `prefill_attention='mla_tc'`, #81) runs the attention past
`index_topk` in the absorbed form on the tensor cores, as SGLang's flashmla_sparse, where Python takes it (rank 512,
rope 64, at most 16 heads a rank):
- `q_latent = W_UK^T q_nope` as one batched bfloat16 cuBLASLt matmul over the heads (gpu_sys's
  `bf16_matmul_strided`);
- `mla_prefill_sparse_tc` over each query's selected rows of the bf16 cache;
- `W_UV` as another batched matmul.

There is no `kv_b_proj` over every cached key. It adds `kv_b_proj`'s two absorbs in bfloat16
(`:bf16_absorb:uk_t`, `:bf16_absorb:uv`). These are made at upload from the block-FP8 codes and scales, as
`_bf16_absorb` makes them. The plan lists them as `A` lines, and `check_decode.py --static` recomputes their bytes
from the shards.

`--prefill-wk bf16`, the default (gpu/resident.py's `prefill_wk='bf16'`, #90), runs the indexer's `wk` over the rows
as SGLang does: the rows rounded to bfloat16 (`bf16_rows`) times `wk` dequantized to bfloat16, on cuBLASLt's bfloat16 matmul
with float32 sums, as `weights_proj` runs. `--prefill-wk fp8`, the default until v0.6.0, quantizes the
rows to e4m3 for the block-FP8 matmul, below SGLang's precision for this Linear. It adds `wk` dequantized at upload (`:bf16_dequant[0]`, each code times its
block's scale in float32, rounded to bfloat16) in place of its `:fp8:cublaslt-scales`. The plan lists it as a `D`
line, and `check_decode.py --static` recomputes its bytes from the shards. Decode's `wk` is unchanged.

Its scratch buffers are made on first use, under ResidentGLM's names.

**Batched decode's spike (#82, M0): `--batch S,.. --prompts FILE`.** This measures a decode step against the number
of sequences S before the real batched decode is written (docs/BATCHED-DECODE.md). It is not checked against Python
and is not served.
- **The caches** hold S slots of `--max-tokens` rows each (a multiple of 32). Slot s takes line s of FILE (cycled),
  a prompt longer than `index_topk`, prefilled with prefill's path on its own rows (`Engine.slot`).
- **A step** is prefill's layer loop over S rows, one a sequence, with prefill's numerics, which are SGLang's for a
  batched step:
  - e4m3 rows into the block-FP8 matmuls and bfloat16 rows into the bfloat16 ones;
  - the norms over the rows;
  - the experts grouped by expert.
- **What depends on a sequence's position and cache** runs once a slot on that slot's rows:
  - its cache rows (`kv_rows_prefill_bf16`, `index_key_rows`);
  - its indexer selection (the key words, `index_scores_chunk_at`, `topk_select_rows`).
- **`slot_ids`** makes the selections rows of the shared cache, so `mla_prefill_sparse_tc` takes every slot's query in
  one launch.
- **The tokens:** `lm_head` on bfloat16 rows and each row's `argmax_pair` end the step, and the host takes the largest
  pair over the ranks.

It needs `--prefill-rows` and `--prefill-attention mla_tc` (TP8 on GLM-5.3), and every prompt past `index_topk`.
There are no graphs. For each S in turn, it writes `tokens-batch-S.txt` (step, slot, position, input, chosen) and
`timing-batch-S.txt` (each step's ms, events on the stream from before the step's host work to after its tokens are
back). A dry run writes the launches and the plan of two steps of each.

**MTP over the batch (#16 with #82): `--batch S,.. --prompts FILE --mtp K --rounds R`.** The same spike with MTP
speculative decoding for all S sequences together. It measures a round's cost against S and K. It is not checked
against Python and is not served.
- **The prompts:** each chunk is prefilled in its slot, then its MTP rows go in with `mtp_prefill_chunk`.
- **A round:**
  1. Drafts 1 to K - 1: the MTP layer over S rows, one a sequence.
  2. The verify step: the model over K + 1 rows a sequence, its token and its drafts. Each slot's rows are consecutive
     positions, so its cache rows and its selection run as a prefill chunk's.
  3. Each slot accepts its drafts up to the first that is not the model's token.
  4. The MTP rows again, K + 1 a sequence, as SGLang's draft extend. The row after the last accepted draft gives the
     next round's first draft.

  Every pass has the same shape whatever the slots accept.
- **Numerics:** the verify step's are a prefill chunk's, which are SGLang's for its batched verify, not the decode
  step's. So a sequence's tokens can differ from its tokens under `--batch` alone.
- **The selection:** each MTP pass runs its own indexer. The config's `index_share_for_mtp_iteration` is not followed.
- **Tokens:** the host chooses every token, one download a pass.

It writes `tokens-batch-mtp-S.txt` (round, slot, position, input, accepted, the tokens) and `timing-batch-mtp-S.txt`
(the drafts', the verify step's, the extend's and the round's ms). A dry run accepts `--accept A` drafts a round
(default K).

**No GPU:**
- `record_launches.py --prompt P --prefill-rows R` records `ResidentGLM`'s prefill and the two steps after it. The
  GPU path's kernels, cuBLASLt calls and tensor maps record where it calls them, so it takes the GPU's branches.
- `glm_decode --dry-run --prompt P --prefill-rows R` writes the same, plus `uploads-vx.bin`, the bytes of each chunk's
  uploads.
- `check_decode.py --static` compares these, in order:
  - every launch;
  - every cuBLASLt call (its shape, workspace and operands);
  - every tensor map;
  - every chunk upload's bytes.

```
python host/decode/record_launches.py --checkpoint PROXY --layers 4 --prompt P.txt --prefill-rows 2048 --out launches.json
host/build/glm_decode PROXY gpu/build DRY --dry-run --prompt P.txt --prefill-rows 2048
python host/decode/check_decode.py --static --trace launches.json --dry DRY --checkpoint PROXY
```

**One GPU:** the same prompt prefilled by both engines, then N greedy steps. Every step must choose the same token,
with bit-identical logits.

```
python host/decode/reference.py --checkpoint PROXY --layers 4 --prompt P.txt --prefill-rows 2048 --generate 32 --out PY
host/build/glm_decode PROXY gpu/build VX --prompt P.txt --prefill-rows 2048 --generate 32
python host/decode/check_decode.py --gpu --vx VX --py PY
```

## Several GPUs (step 4)

`--rank R --ranks N` makes the engine rank R of a tensor-parallel job of N, as gpu/tp_serve.py builds a rank under
the README's serve command (one-shot sums):
- **Its slice of the model** (gpu/tp.py's split): q_b_proj, kv_b_proj, the MLPs' and experts' gate_proj and up_proj,
  and lm_head by rows; o_proj and the down_projs by columns; everything else whole. A column slice uploads from the
  shard in one strided copy (gpu_sys's `upload_rows`, cuMemcpy2D). Its heads are padded to 16 for mla_tc_at with
  heads of zeros, as ResidentGLM pads them.
- **The cross-rank sums**:
  - decode: `tp_all_reduce` after the attention and after the MLP or experts. It reads every rank's part of a peer
    buffer (gpu_sys's `PeerBuffer`, Vx's peer memory, laid out as gpu/tp.PeerSum's), from the PTX: it writes its own
    part while reading it as one of the ranks', which a direct call's views refuse;
  - prefill: an NCCL all-reduce of the chunk's rows at the same two places (`prefill_sum="nccl"`);
  - the head: each rank's vocabulary rows, its (largest logit, id) pair, the pairs gathered with NCCL for
    `decode_next`.

  NCCL is std::collective's, on the engine's stream, so a graph captures it.
- **The job**: live, the rank joins it (std::collective's `join_job`, which takes the network right) on GPU R.
  `host/decode/ranks.sh N ...` starts the N ranks with a new `VX_NCCL_ID_FILE`, and stops them all if one fails.
- **Direct calls on GPU 0 only**: Vx 8b95's runtime takes a declared nvptx64 `Topology` (machine-sm90.vx's
  `Device`) for `Topology::GPU[0]` and sets device 0 before each launch of a spawn function. On GPU R it would load
  the kernel in GPU 0's context and launch it on GPU R's stream (CUDA_ERROR_INVALID_HANDLE). So ranks 1..N-1
  launch the 8 direct kernels on the PTX path, from build_kernel.sh's PTX; rank 0 calls them.

**No GPU:** `record_launches.py --rank R --ranks N` records ResidentGLM as rank R, its collectives and peer memory
recording; the check compares every launch, every collective (`N op in=.. out=..`), and each rank's weight slices
against Python's uploads.

```
python host/decode/record_launches.py --checkpoint PROXY --layers 4 --rank 3 --ranks 8 --out launches.json
host/build/glm_decode PROXY gpu/build DRY --dry-run --rank 3 --ranks 8
python host/decode/check_decode.py --static --trace launches.json --dry DRY --checkpoint PROXY
```

**N GPUs:** the same prompt on both engines' jobs. Every rank must choose the same tokens as Python, and rank 0's
vocabulary rows of the logits must be bit-identical.

```
python host/decode/reference.py --checkpoint PROXY --layers 4 --prompt P.txt --prefill-rows 2048 --generate 32 --ranks 8 --out PY
host/decode/ranks.sh 8 PROXY gpu/build VX --prompt P.txt --prefill-rows 2048 --generate 32
python host/decode/check_decode.py --gpu --vx VX --py PY --ranks 8
```

## MTP speculative decoding (#16, off unless `--mtp`)

`--mtp K` decodes greedily with the checkpoint's MTP layer drafting up to K tokens a step (glm_decode/mtp.vx, after
docs/MTP.md). It needs `--prefill-rows`. It follows a greedy request of `glm-vx-serve --mtp K` (host/serve/README.md):
ResidentSequenceModel with mtp_drafts, gpu/speculative's PromptRows and Speculator, over ResidentGLM(mtp=True,
many_attention='rows', many_linear='rows', many_moe='grouped'), launch for launch:
- **The prompt**: each prefill chunk, then its MTP rows:
  - the chunk's final hidden rows (`prefill_hidden_rows`);
  - the previous chunk's last row as an `mtp_step`, now that its next token is known;
  - the chunk's other rows with prefill's kernels (`mtp_prefill_chunk`: enorm and hnorm over the rows,
    `concat_rows`, eh_proj on cuBLASLt in bf16, then prefill's layer as the MTP layer).
- **The last prompt token**: a decode step (the server's `forward(logits='greedy')`, the same kernels on the same
  inputs as `device_step`), and its final hidden state is downloaded for the MTP layer.
- **Each step** (the server's `V token budget`; the first one runs the prompt's MTP rows still owed):
  - Up to K `mtp_step`s, at most the budget minus one. Each step's inputs are made on the device (`rows_inputs`),
    and its draft stays in the step's token list (`token_next`), so the next step reads it there.
    - The first draft starts from the prompt's last hidden state, uploaded, or from a verify step's row.
    - With no draft (one token left), a one-token verify step.
    - A one-token prompt's first step has no draft: Python's `mtp_step` has no device inputs at position 0. That
      step writes the MTP row at 0 alone, from uploaded inputs.
  - One verify step of the round's token and its drafts (`forward_many`):
    - every layer's projections for all the rows at once (`fp8_matvec_cvt_tiles_m4` on up to four rows a launch,
      q_a, kv_a and wk together in `fp8_matvec_cvt_tiles3_m4`, a dense MLP's `fp8_moe_cvt_gate_up_rows` and
      `bf16_matvec4_rows`), with the decode step's bits (`--mtp-linear tokens`: a row at a time with the decode step's
      kernels);
    - the attention kernels run once for all the rows (the `*_rows_at` kernels), the indexer's scores and top-k too
      (`index_scores_mma_hist_rows_at`, `topk_select_bitmap_rows_at`: the decode kernels' blocks on each row's inputs);
    - the routed experts are grouped by expert as in prefill (e4m3 inputs, as SGLang's; `--mtp-moe rows`: a token at
      a time with the decode step's kernels);
    - its cross-rank sums are one `tp_all_reduce` for all its rows, over a peer buffer for that row count.
  - The host reads the verified tokens and the drafts back once. Drafts are accepted up to the first that differs,
    and the accepted drafts' MTP rows are written again from the model's hidden states.

Each step's layers are a graph keyed as `_replay` keys it.

Live, it writes `tokens-mtp.txt` (position, token) and `rounds-mtp.txt` (each step's position, drafts, accepted drafts
and device ms, and of them the drafts' and the verify step's ms). Because of the grouped experts' e4m3 rounding, the
tokens are close to plain greedy decoding's (`--generate` without `--mtp`), not equal. With `--mtp-moe rows` the
verify step runs the decode step's kernels on the same inputs, so its tokens should be plain greedy decoding's bit for
bit: gpu/test_resident_many.py checks that of the Python reference on the CPU emulator.

**No GPU:**

```
python host/decode/record_launches.py --checkpoint PROXY_MTP --prompt P.txt --prefill-rows 2048 --mtp 3 --rounds 3 --accept 1 --rank 3 --ranks 8 --out launches.json
host/build/glm_decode PROXY_MTP gpu/build DRY --dry-run --prompt P.txt --prefill-rows 2048 --mtp 3 --rounds 3 --accept 1 --rank 3 --ranks 8
python host/decode/check_decode.py --static --trace launches.json --dry DRY --checkpoint PROXY_MTP
```

`PROXY_MTP` is a proxy with the MTP layer (`python -m validation.write_proxy --layers 4 --mtp`). A dry run reads zeros
back, so every draft agrees, unless `--accept A` makes each step accept A drafts (both engines). `--rounds R` runs R
steps with a budget of K + 1. `--generate N` instead runs steps until N tokens, each with what is left as its budget,
as a request's `max_tokens` does.

**8 GPUs:**

```
host/decode/ranks.sh 8 MODEL gpu/build VX --prompt P.txt --prefill-rows 2048 --mtp 3 --generate 256
```

## Step time

`--time W,N` on both engines replays the last step's graph W times untimed, then N times timed: a CUDA event recorded
on the engine's stream just before and just after each graph launch, and the end waited for before the next replay.
Each replay is one decode step, from the token the step before chose. They write `timing-vx.txt` and
`timing-py.txt`, one replay's device time in ms a line. This is one GPU's step time, for diagnosis. It is not a
served number: those are measured on the 8×H200, under Vx's
[docs/benchmarking_policy.md](https://github.com/vx-lang/Vx/blob/main/docs/benchmarking_policy.md).

```
python host/decode/reference.py --checkpoint PROXY --layers 4 --prompt P.txt --generate 0 --time 20,200 --out PY
host/build/glm_decode PROXY gpu/build VX --prompt P.txt --generate 0 --time 20,200
```
