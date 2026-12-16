# Kernels through Vx's own GPU path (`spawn on`)

The kernels in `gpu/*.vx` reach the GPU through a hand pipeline: `vxc --emit-llvm`, then
`gpu/toolchain/build_ptx.sh` swaps `vx_gpu_*` externs for NVVM, then `llc`. The kernels here
are the same kernels written as a `spawn on(Topology::Device)` region. vxc itself outlines
the region, lowers it through the gpu dialect and NVVM, and `vxc --emit-ptx` writes the PTX
with a manifest of its parameters. `build_kernel.sh` runs that and checks the manifest against the
PTX (`spawn.awk`; the build needs bash and a POSIX awk, no Python). There is no extern adapter and no `llc` step of ours.

Each region gets its launch shape from its `across` loops (Vx #252, merged as #2095 to #2097):
`for blk in 0..(n - 1) / 256 + 1 across blocks { for t in 0..256 across lanes { .. } }` is a grid
of `(n - 1) / 256 + 1` blocks of 256 lanes, which the manifest's `launch` records. The block
loop strides by the grid and a lane loop by the block, so any grid and block the caller passes
also cover every pass. A kernel whose rows have a run-time length writes a rank-2 tensor
(`out[row][col]`), because the race proof (L4) reads an index only as a sum of loop indices
times numbers; `launch.py` passes a rank-2 `DeviceTensor` as its 7-word descriptor. A row's
index may then be anything, as in topk's `hist[t][digit]`.

All 57 kernels build with Vx main from 12fea615 on; the repo is tested with a4045882 (mla_tc_at needs #3490's lanes::copy_rows_async), which
also builds the CPU library in minutes (950a6f71, Vx #3326). #2979 lets the code after a nest of blocks
(which the last block to finish runs) keep shared-memory tensors, which topk_radix's per-round
scan and sort need. 60fea665's atomics take a `&mut` tensor (#2949),
mark no atomic target read-only (#2943) and let a write go to a slot that an atomic fetch_add gave
(#2969), which topk_radix's gather needs; #2938 keeps mla_heads_at's lane rows in registers.
a9d832fd's race proof accepts mla_heads_at's writes under `lane == 0`, and since #2648 every `lanes::` reduction is a shfl.bfly tree, so each lane gets
lane 0's bits. 4ecbecb9 (#2375, Vx #2362) loads a `&`
tensor through the read-only cache (`ld.global.nc`) and, since the machine files give HBM
`alignment: 16 B`, four words at a 16-byte boundary as one `ld.global.nc.v4`: bf16_matvec4 and
int4_matvec4 read their weights and x that way. Every `&` tensor must then start on 16 bytes;
build_kernel.sh records each parameter's `align` in the manifest and both launchers check it. c1dc2752
(#2363, Vx #2361) lets an `across` loop call `f32::from_bits` many times and in any position,
which device.vx's bit-cast `bf16_decode!` needs. Everything else they need came by 371c2bae: the `lanes::` reductions
(#2117, #2124, #2128) and #2134 (several libraries in one process each run their own kernel).
mla_decode uses the code of a group of blocks and its arrival counts (#2185 to #2188). mla_decode_at
uses #2240's uniform reads of a `&` tensor parameter, so the step buffer can bound its blocks' work,
and #2247, which declares a block of more than 256 threads to ptxas so its 1024 threads fit in
registers. The other 39 build with Vx main from c3716538 on. Vx main no longer parses
`grid([..]) block(n)`. What the proof takes in a loop shapes them:

- **No calls it cannot read.** A function call (other than the stdlib's pure scalar ones, such
  as `f32::sqrt` and `f32::fast_exp`), an `mlir!` block and `barrier()` are refused in an
  `across` loop. So `device.vx` holds macros, which expand in the loop: the decoders and
  `sigmoid`.
- **Reductions are Vx's.** `lanes::sum` and `lanes::max` (Vx #260, #2117) combine a tensor's
  elements over the lanes of a block or of a subgroup, in the hand kernels' order (offsets 16, 8,
  4, 2, 1 with shuffles, then a second group over the warps' results), so the results stay the
  same to the last bit. A warp-per-row kernel runs `for w in 0..4 across subgroups`, each
  subgroup's lanes writing its row of a [4, 32] tensor and summing it. router picks each expert
  with `lanes::argmax(&scores, &ids, 32)` (#2128), the hand kernel's combine: an empty lane
  (id -1) never wins, then the larger score, then on a tie the lower id.
- **Results that do not depend on the launch.** A block reduction follows the hand kernel
  launched with `threads` threads, which the norms, softmax and mla_partial take as a parameter:
  a 1024-lane loop in which lane t < threads sums d = t, t + threads, .. and the rest add zeros.
- **Uniform control around lane loops.** A condition or loop bound around a lane loop may read
  only block indices and host values, so data-dependent state (mla_partial's m and l, topk's key
  prefix) lives in shared memory, and a one-lane loop updates it after the lanes have read it.
- **exp is libdevice's.** `f32::fast_exp` is expf from libdevice, where the hand kernels use
  `ex2.approx.ftz.f32(x * log2 e)` in an `mlir!` block; the five kernels with exp differ from
  them in the last bits (the hardware tests compare them within 1e-5) until an `across` loop takes
  an `mlir!` block that declares it writes nothing (Vx #2076 D1 to D3).

`probes/` and `fp8_gemm/` (wgmma, TMA, mbarriers) are not built: their `mlir!` blocks wait for
declared writes (Vx #2076).

Two launches use the same PTX:

- **Vx launches it.** `build_kernel.sh --library` also builds `lib<kernel>.so` from the same file, and
  `vx_launch.py` calls its `pub extern fn`: Vx's CUDA runtime launches the kernel with that shape, on
  the legacy default stream, without waiting for the GPU. The tensors must come from
  `CUDAContext(primary=True)`, the context Vx's runtime uses; they are passed with no copy.
  `VxKernel(...)(..., stream=s)` launches on our stream `s` instead (Vx's `vx_cuda_set_stream`,
  #2100, set for the call; the stream set before is put back after it), so `s.capture()` can
  record Vx's launches, with ours, into a CUDA graph. Call each kernel once before capturing.
- **Python launches it.** `launch.py` (on `gpu/runtime.py`) launches the PTX with the manifest's
  shape, or with any grid and block the caller passes (the hardware tests sweep them).

| Kernel | Replaces | Registers (sm_80) |
| --- | --- | --- |
| `add.vx` | `glm_vx_gpu_add` | 20 |
| `copy.vx` | `glm_vx_gpu_copy` | 17 |
| `scale.vx` | `glm_vx_gpu_scale` | 18 |
| `scaled_add.vx` | `glm_vx_gpu_scaled_add` | 20 |
| `rope_glm.vx` | `glm_vx_gpu_rope_glm` | 28 |
| `rope_strided.vx` | `glm_vx_gpu_rope_strided` | 28 |
| `matvec.vx` | `glm_vx_gpu_matvec` | 25 |
| `matvec_heads.vx` | `glm_vx_gpu_matvec_heads` (out is [heads, out_stride]) | 32 |
| `index_scores.vx` | `glm_vx_gpu_index_scores` | 29 |
| `bf16_matvec.vx` | `glm_vx_gpu_bf16_matvec` | 31 |
| `bf16_matvec4.vx` | new: `bf16_matvec` reading four u32 words a lane step, eight weights (#30) | 39 (sm_80), 31 (sm_90) |
| `bf16_matmul.vx` | `glm_vx_gpu_bf16_matmul` (out is [M, N]) | 37 |
| `int4_matvec.vx` | `glm_vx_gpu_int4_matvec` | 33 |
| `int4_matvec4.vx` | new: `int4_matvec` reading four u32 words a lane step, 32 codes in one group (#30) | 48 (sm_80), 40 (sm_90) |
| `int4_matmul.vx` | `glm_vx_gpu_int4_matmul` (out is [M, N]) | 40 |
| `fp8_matvec.vx` | `glm_vx_gpu_fp8_matvec` | 45 |
| `fp8_matvec4.vx` | new: `fp8_matvec` reading sixteen codes a lane step (weight viewed as u32, cols % 16 == 0) as one `ld.global.nc.v4`, decoded by `fp8_decode!`'s bit cast (#30). A lane step with no NaN code and \|scale\| < 256 takes `fp8_word_terms_fast!` (sign and exponent placed in two or three integer ops, scale * 2^120 folded, no NaN select): 127 sm_90 instructions per 16 codes where it took 209, the same bits | 63 (sm_80), 48 (sm_90) |
| `fp8_matvec4_rows.vx` | new: `fp8_matvec4` for m = 1 to 4 vectors on one read of the weight, each row bit for bit `fp8_matvec4`'s (MTP verification of k + 1 tokens, #16); out is [4, rows]. x loads are scalar for now (the per-vector guards), the weight one `ld.global.nc.v4`; the same fast lane steps as `fp8_matvec4` | 64 (sm_80), 56 (sm_90) |
| `argmax_rows.vx` | new: numpy.argmax of each row (the first index on a tie), one block a row combined by `lanes::argmax`: greedy decoding's token on the device, so a step downloads one id a row in place of the logits (#16) | 20 (sm_80), 19 (sm_90) |
| `fp8_matmul.vx` | `glm_vx_gpu_fp8_matmul` (out is [M, N]) | 46 |
| `gemm_f32.vx` | `glm_vx_gpu_gemm_f32` | 32 |
| `topk.vx` | `glm_vx_gpu_topk_stable` (its own scratch: `gpu.topk.spawn_buffers`) | 32 |
| `topk_sort.vx`, `topk_sort_at.vx` | new: the same selection for up to 2048 tokens, one shared-memory bitonic sort, no scratch (#32); `_at` reads tokens from the step buffer | 22 (sm_90) |
| `topk_chunks.vx`, `topk_merge.vx` (and `_at`) | new: the same selection past 2048 tokens, no histogram (#32): a block sorts each 2048-token chunk, then `ceil(log2(chunks))` launches merge sorted rows pairwise, keeping the first 2048; `_at` reads tokens from the step buffer, captured for `max_tokens` | 24, 26 (sm_80) |
| `topk_radix.vx`, `topk_radix_at.vx` | new: the same selection past 2048 tokens by radix select (#32): nine launches of one 512-lane block per 4096 tokens. Rounds 0 to 7 count one byte of (key, position reversed) with atomic adds into `hist`; the last block to finish scans it, keeps the threshold so far in `state` and zeroes `hist`. Round 8 gathers the selected values into atomic-count slots, and its last block sorts them, writes the ids and zeroes `count`. `ResidentGLM(long_topk='select')`; `_at` reads tokens from the step buffer | 32, 32 (sm_80); 32, 40 (sm_90) |
| `topk_select.vx`, `topk_select_at.vx` | new: the same set past index_topk in position order, with no sort (#32): one block of 1024 lanes; four one-byte rounds of a radix select into shared histograms (`-fweak-relaxed-atomics`) find the threshold key and how many keys equal to it to take, then a scan of each lane's run gives each slot, which the lane of its index finds. 13.2 us at 3001 tokens in the step against 57.4 for the chunk sort and merge. `ResidentGLM(long_topk='position')`, the default; `_at` reads tokens from the step buffer and writes nothing up to k | 21, 22 (sm_80); 24, 22 (sm_90) |
| `rmsnorm_rows.vx` | `glm_vx_gpu_rmsnorm_rows`, and `glm_vx_gpu_rmsnorm` as rows = 1 | 23 |
| `residual_rmsnorm.vx` | `glm_vx_gpu_residual_rmsnorm` | 24 |
| `layernorm.vx` | `glm_vx_gpu_layernorm` | 26 |
| `softmax_rows.vx` | `glm_vx_gpu_softmax_rows`, and `glm_vx_gpu_softmax` as rows = 1 | 29 |
| `swiglu.vx` | `glm_vx_gpu_swiglu` | 25 |
| `router.vx` | `glm_vx_gpu_router` | 25 |
| `mla_partial.vx` | `glm_vx_gpu_mla_partial` (numerator [tasks, rank], stats [tasks, 2]) | 27 |
| `mla_merge.vx` | `glm_vx_gpu_mla_merge` (out is [heads, rank]) | 32 |
| `expert_matvec.vx` | new: matvec of the routed expert chosen on the device | 39 |
| `bf16_expert_matvec.vx` | new: the same for bf16 experts | 32 |
| `int4_expert_matvec.vx` | new: the same for INT4 experts | 38 |
| `fp8_expert_matvec.vx` | new: the same for FP8 experts | 47 |
| `expert_scaled_add.vx` | new: scaled_add with that expert's router weight | 32 |
| `moe_gate_up.vx` | new: gate, up and SwiGLU of all k routed experts in one launch | 56 |
| `moe_down.vx` | new: down and the weighted sum over the k experts in one launch | 48 |
| `bf16_moe_gate_up.vx`, `bf16_moe_down.vx` | new: the same for bf16 experts | 47, 47 |
| `int4_moe_gate_up.vx`, `int4_moe_down.vx` | new: the same for INT4 experts | 47, 47 |
| `fp8_moe_gate_up.vx`, `fp8_moe_down.vx` | new: the same for FP8 experts | 69, 56 |
| `fp8_moe4_gate_up.vx`, `fp8_moe4_down.vx` | new: the FP8 pair reading sixteen codes a lane step through `fp8_row_dot4!` (#31), with its fast lane steps | 80, 64 (sm_80); 72, 56 (sm_90) |
| `mla_chunks_at.vx` | new: `mla_decode_at` with 32 tokens a chunk, one subgroup a token (#33); equal to rounding | 32 (sm_90) |
| `mla_heads_at.vx` | new: `mla_chunks_at` with four heads a block, each selected latent row read once for them (#33); equal to `mla_chunks_at` bit for bit; buffers per group of four heads; lane 0 keeps each warp's token and scores (Vx a9d832fd) | 32 (sm_80, 36 B spills), 32 (sm_90, 20 B spills; ptxas's choice for a 1024-thread block); #2938 keeps its lane rows in registers, 17.6 KB shared memory |
| `mla_flash_at.vx` | new: flash decoding (#33): block (group of 16 heads, split), two heads a subgroup; each lane's query, sums and softmax state stay in registers for the whole token loop (Vx #3475, 243ea31c: tiles accessed only at `[w][..][lane]`), and the next token's row is loaded while one is scored; scores equal `mla_chunks_at`'s bit for bit, out to rounding | 128 (`spawn-maxnreg`; ptxas would take 139), no local or shared memory |
| `mla_flash_merge_at.vx` | new: merges `mla_flash_at`'s splits (at most 64); a subgroup merges 16 splits for four columns a lane in branch-free, constant-length loops, then the block merges the four | 32 |
| `mla_tc_at.vx`, `mla_q_bf16_at.vx`, `store_row_bf16_at.vx` | new: MLA decode on the tensor cores with a bf16 cache (mla_kernel='tc', #33): 16 heads and one 32-token chunk a block, rows gathered with lanes::copy_rows_async (cp.async), scores and P @ rows with mma.sync, O copied from the mma registers; the queries in bf16 in its tile layout (mla_q_bf16_at) and the bf16 cache rows (store_row_bf16_at); merged by mla_flash_merge_at | 115 (`spawn-maxnreg` 128), 68 KB shared memory |
| `mla_prefill_sparse_tc.vx` | new: prefill attention past index_topk in the absorbed form (prefill_attention='mla_tc', #63): one block a query for the rank's heads padded to 16, each query's selected cache rows (or every key within index_topk) in mla_tc_at's chunks of 32, gathered with lanes::copy_rows_async, scores and P @ rows with mma.sync (bf16 products, f32 sums), the softmax across chunks in registers; out is [queries * 16, rank] | 128 (sm_90, `spawn-maxnreg` 128; 68 B spills) |
| `bf16_rows.vx` | new: the first `count` rows of x as bf16 (nearest even), cuBLASLt's bfloat16 matmul input for the BF16 Linears over prefill_chunk's rows (#63) | 17 (sm_90) |
| `kv_rows_bf16_at.vx` | new: `store_row_bf16_at` of the latent row and of the RoPE'd rope key (`rope_strided`'s arithmetic) in one launch, for `mla_kernel='tc'` under graph replay with `ResidentGLM(fuse_glue=True)` (#39); the same bits as the three launches: 2.1 us in the H200 step against 2.4 + 1.4 | 20 (sm_80); 26 (sm_90) |
| `index_scores_tc_at.vx` | new: the indexer's scores on the tensor cores (`ResidentGLM(index_kernel='tc')`, #32), under graph replay: q and the key rows rounded to bf16 in shared memory, `keys @ q^T` with mma.sync and f32 sums, then each lane adds one token's `w * relu(scale * s)` over the heads in head order; 128 tokens a block of four subgroups. To bf16 rounding of `index_scores_at` (SGLang's indexer rounds both to FP8) | 166 (sm_80), 142 (sm_90); 56 KB shared memory |
| `index_mma/index_scores_mma_at.vx` (generated by `gen_index_mma.py`; own `build.sh`, PTX only) | new: `index_scores_tc_at`'s arithmetic with a warp's work as one inline-PTX block in an `mlir!` macro (`ResidentGLM(index_kernel='mma')`, #32): float4 loads of the f32 key and query rows, `cvt.rn.bf16x2.f32`, 64 `mma.sync` from registers, `w * relu(scale * s)` and the head sum by shuffles; Vx writes `out[first + lane]`. 3.9 us at 3001 tokens, 6.7 at 32768 on the H200, where SGLang's FP8 kernel takes 3.6 (evidence/h200-20261117-v). No host library, so only the GPU runs it | 132 (sm_80, sm_90); no shared memory |
| `index_mma/topk_select_ilp_at.vx`; `index_scores_{mma,fp8}_hist_at.vx`, `topk_select_ilp_hist_at.vx`, `topk_mb_{list,write}_at.vx` (`topk_common.vx`; generated by `gen_index_mma.py` / `gen_topk_hist.py` where so marked; PTX only) | new (#32): the indexer top-k in fewer passes over the scores, the same set and order as `topk_select_at`. `topk_select_ilp_at` (`long_topk='ilp'`): three passes, one block (a 4096-bin histogram of the keys' top 12 bits, the threshold bin's keys listed in shared memory with each warp's count above it, the write by warp with vote.ballot and %lanemask_lt). `'ilp_hist'`: the scores kernels' `_hist_at` twins count the bins as they write the scores, and `topk_select_ilp_hist_at` reads the scores twice and zeroes the bins; past `topk_blocks_from` tokens, `topk_mb_list_at` + `topk_mb_write_at` do the same over blocks of 8192 positions (the last block of the first finds K). Checked against `validation/topk_ilp_model.py` (numpy, pass by pass); the H200 numbers are #32's | 31 (ilp), 134 / 112 (hist scores), 32 + 29 (mb) |
| `fp8_matvec_heads_cvt.vx` | new: `fp8_matvec_cvt_tiles` in row groups (#42), the MLA value absorb straight from `kv_b_proj`'s FP8 codes as stored (fp8_kernels='cvt'): output row (head, i) reads stored row head * period + offset + i with that row's own scales (GLM-5.3's 448-row heads put two heads in a scale block) and its head's x; four rows a warp (device.vx's `fp8t_tiles_rows_ab_at!`); with period = group, offset 0 each row equals the dense kernel's, bit for bit; sm_90 and `_ref` builds | 56 (sm_90), no spills |
| `fp8_matvec_cols_cvt.vx` | new: the MLA query absorb from the same codes (#42): each head's nope rows summed down the latent columns, q_latent[h] = W_k[h]^T q_nope[h], with no transposed copy; a block takes a head's 128 columns, a lane one word, 16 subgroups twelve rows each with every load first, then the block sums the partials | 32 (sm_90), no spills |
| `mla_decode.vx` | new: mla_partial and mla_merge in one launch (Vx #2187 code of a group, #2188 arrival counts) | 31 |
| `kv_cache_rows_at.vx`, `index_key_rows_at.vx`, `fp8_matvec_cols_cvt_rows.vx`, `fp8_matvec_heads_cvt_rows.vx`, `mla_q_rope_bf16_rows_at.vx`, `mla_tc_rows_at.vx`, `mla_flash_merge_rows_at.vx` | new: the MTP verify step's attention over forward_many's rows (`ResidentGLM(many_attention='rows')`, #63 item 8), one launch a kernel for all the tokens: each is its decode kernel (kv_rows_bf16_at with its rmsnorm, index_key_at, the two FP8 absorbs, mla_q_rope_bf16_at, mla_tc_at, mla_flash_merge_at) with a row dimension folded into the block index (so every write index stays linear for the race proof), reading each row's position, counts, cos and sin from forward_many's input rows; the cache rows are written at the first row's position + t (consecutive rows), a row whose own step disagrees writes nothing. Per row the decode kernel's bits (gpu/test_spawn_verify_host.py) | sm_90: 28, 32, 64, 55, 38, 108, 32; no spills |

The five expert kernels let a decode step run its MoE without reading the router's ids on the
host (`gpu/resident.py` downloads them on every MoE layer today, a sync that also keeps a decode
step out of a CUDA graph). Each takes all experts' weights back to back and the router's `ids`, and
runs the expert in slot `slot` of ascending id order (`ascending_slot!` in `device.vx`), the order
the official Experts sums in. Each equals its plain kernel on that expert's weights, bit for bit.

The fused MoE kernels do a decode MoE layer's routed experts in two launches instead of five per
expert. `moe_gate_up` writes every expert's SwiGLU output, in ascending id order, to one buffer;
`moe_down` has each output row add its k weighted terms itself, in that order, so it needs no
atomics. A block is one output row: its 8 warps share the k experts' dot products (#31), and one lane
then adds the weighted terms in order. The arithmetic is unchanged, so the result equals the per-expert kernels (from zeros) bit for bit, which
`gpu/test_spawn_vx_host.py` checks for each format and for the fused gate_up layout. Each warp
finds the ascending order once (`id_rank!`, `slot_of_rank!`); the dot products are `device.vx`'s
`*_row_dot!` macros, the per-expert kernels' loops. `ResidentGLM(..., device_experts=True)`
(gpu/resident.py) runs its MoE layers through them, with each expert projection uploaded once per
layer as one tensor; `gpu/test_resident.py` checks the logits against the host loop bit for bit on
the CPU, and `gpu/test_resident_device_experts_hardware.py` does the same on a GPU (not run yet).

`mla_decode` is a grid of heads x splits: block (h, split) runs mla_partial's task, and the code
after the split loop, head h's group code (Vx #2187), runs in the block of h's last split to end,
as soon as h's splits end: mla_merge for h, on all its lanes. It takes the heads' arrival counts as
its last parameter, `arrivals` (Vx #2188): `heads` int32s, zeroed once; each head's last split zeroes
its count again, so launches and graph replays reuse the buffer. numerator and stats are rank 3,
[heads, splits, ..], so the race proof sees each split write its own elements. It equals
mla_partial then mla_merge bit for bit (`gpu/test_spawn_vx_host.py`; on a GPU,
`gpu/test_spawn_hardware.py`, three launches on one buffer), and `ResidentGLM(...,
fused_attention=True)` runs it.

All assemble with ptxas for sm_80 with no spills; none has run on a GPU yet. The norms, softmax
and mla_partial launch 1024 lanes; a warp-per-row kernel has four rows per block of 128.
topk keeps gpu/topk.vx's radix select, then, because the hand kernel's compaction and rank write
at computed positions, puts each lane's candidates in its own column of scratch, gathers them,
and sorts them by (key, position) as one i64 with a bitonic sort (a numpy model of it matches
`np.argsort(-scores, kind='stable')`). Not ported: gemm_tf32 (`mma.sync m16n8k8`: #350).
`probes/` holds tensor-core probes (mma.sync on sm_80, wgmma bf16 and block-FP8 on sm_90a) with
register-tensor accumulators; see `probes/README.md`. `fp8_gemm/` holds the block-FP8 GEMM for
H100 (TMA, mbarrier ring, wgmma e4m3; sm_90a, its own `build.sh` and machine file); see
`gpu/FP8-GEMM.md`. Both are still written with `grid([..]) block(n)` and wait for Vx #2076.

`gpu/test_spawn_hardware.py` checks each against the hand kernel, bit for bit (within 1e-5 for
the five with exp), on a GPU, and
`gpu/test_spawn_vx_launch.py` checks Vx's launch of each against Python's launch of the same
PTX with the same shape, bit for bit (run it also with `VX_CUDA_SYNC=1`).
`gpu/test_spawn_vx_graph.py` runs a chain of Vx launches on our stream and as a replayed CUDA
graph (also mixed with Python launches), bit for bit against the legacy stream, and checks that
Vx stops a capture on `VX_CUDA_SYNC=1` or `VX_TIME_KERNEL`; it needs the libraries built with
#2100.

`gpu/test_spawn_vx_host.py` needs no GPU: with no device visible, Vx runs each region in order
on the CPU (`gpu/spawn/host.py` calls a library with NumPy arrays, in one worker process
with no device visible). It checks the 25 ports against NumPy, and the expert kernels against the plain ones, bit for bit where the reference follows the hand
kernel's order (lane-strided partials, the warp tree 16, 8, 4, 2, 1, the block's second stage),
which is every kernel without exp; the others to 2e-6 (1e-5 for MLA). That pins the order Vx
#260's ordered reductions must keep. Run it after `build.sh` (with `VX_DISPATCH_LIB`).

## Build

```sh
VXC=/path/to/vxc PTXAS=/usr/local/cuda/bin/ptxas gpu/spawn/build.sh   # -> gpu/build/spawn/
# and the libraries Vx launches from (vxc needs llvm-config on PATH):
VX_DISPATCH_LIB=/path/to/libvx_cuda_dispatch.so VXC=... gpu/spawn/build.sh
```

A launch size is a number, a parameter, or computed from parameters with `+ - * / %`
(truncating, in i32), and the manifest records which. `launch.py` evaluates a computed size as
Vx does. The library's `pub extern fn` takes every parameter of the function, so each must be one the
kernel uses, and `build_kernel.sh` refuses a library whose embedded kernel is not the PTX it checked.

Each file holds one `pub extern fn glm_vx_spawn_NAME` with one `spawn on` region (since Vx #3896 only an
`extern fn` gets the C symbol that `lib<kernel>.so` and the CPU tests call; `build_kernel.sh --library` refuses a plain
`pub fn`), and may start with
`// spawn-include: device.vx` to paste the helpers in front, and `// spawn-vxc: -fFEATURE` for a
vxc feature flag on that kernel only. topk_radix takes `-fweak-relaxed-atomics`: Vx makes each
relaxed atomic an acquire, so no relaxed read is reordered with a later write (no load
buffering), and NVPTX gives that a `fence.acq_rel.sys` after every atomic, the shared-memory
counts of the hot loop too. No lane of topk_radix orders memory by a relaxed atomic: a gather's
store goes to the slot its fetch_add returned, a last block's read and clear of a count is one
lane on one address, and the blocks reach the last block through the arrival's own fences, which
the flag keeps. The PTX entry has the function's
name, and its parameters are the function's parameters, in declared order (Vx
`docs/lang/abi.md` section 3.5); a rank-1 tensor is five u64 (base, aligned pointer, offset,
size, stride). `launch.py` takes the arguments by name.

`build_kernel.sh` does not take vxc's manifest on trust. It refuses one whose scalar widths or
descriptor layout differ from the PTX, whose mutable tensors are not the ones the kernel
stores to, or whose element types differ from the width of the loads made through each tensor
(address arithmetic is traced from the descriptor's pointer).
`device.vx` holds macros: the bf16, binary16, INT4 and FP8 decodes, and `sigmoid`.

## Performance: what to measure first (from the PTX, not yet timed)

- **Reductions.** With `lanes::` (Vx #260), a warp-per-row kernel has one barrier where it had
  seven, a block reduction two where it had eleven, and every kernel with a reduction uses 13 to
  17 fewer registers. router's argmax shuffles too (`lanes::argmax`), in place of five lane loops on
  shared memory.
- **Inner loops are not unrolled.** The hand kernels' `for` over `(cols + 31) / 32` steps unrolls
  four times (four load pairs in flight); the spawn kernels' `while` keeps one. Unrolled by hand in
  the same order (bit for bit the same) it costs registers, so whether it pays is a measurement:
  try it on matvec, bf16_matvec, matvec_heads, bf16_matmul and index_scores.
- **Registers.** The spawn kernels use 17 to 46 (table above); matvec, bf16_matvec and matvec_heads 25 to 32,
  as the hand ones (26 to 32). vxc's device code is LLVM O2 (MLIR's NVVM target default); O3 adds
  10 to 30 registers to most kernels and unrolls none of these loops.
- **topk** keeps its per-lane histograms in global memory (`scratch`, 256 x 256 per pass).
- Neither side contracts to FMA (`mul.rn` + `add.rn`), so that is not a difference.

## What Vx is missing

| Need | Today | Vx issue |
| --- | --- | --- |
| Reductions (sum, max) in an `across` loop | `lanes::sum` and `lanes::max`, ordered as the hand kernels; and `lanes::argmax` for router; #2117, #2124 and #2128, on main | #260 |
| Device functions in an `across` loop | refused (the proof does not read their bodies); the helpers are macros | #2076 D4 |
| `mlir!` blocks in an `across` loop (exp as the hand kernels, wgmma, TMA) | refused; exp is libdevice expf, the tensor-core kernels are not built | #2076 D1 to D3 |
| A stable entry name and documented parameter order | `vxc --emit-ptx` (PR #1964): the entry is the function's name, the parameters its own in declared order | #251 |
| Correctly rounded sqrt / div (the norms) | `sqrt.approx` / `rsqrt.approx` in 390c2534; `sqrt.rn` + `rcp.rn` with PR #1955 | #1944 |
| Bit casts (`f32::from_bits`) | not a pure call to the proof; bf16 decode uses exact arithmetic instead | #1943 |
| Scalars passed by value | E6003 unless `machine.vx` lists CPU_DRAM as visible | #1947 |
| Raw pointers in a region | silent host fallback before PR #1959, which takes them and warns on any other fallback; kernels take `[?]` tensors | #1945 |
| Shared memory `::new()` | zero-fill races with other warps; use `unsafe { ::uninit() }` | #1946 |
| A Vx build of the same file (exe or .so) | the host copy of a GPU-only helper stops the program; PR #1958 | #1942 |
| Grid and block chosen by the program | `across` loops (merged, #2095 to #2097) | #252 |
| Launch without a device sync each time | waits only before a copy to the host, a free, or exit; merged as #2098 (was #2066) | #25 |
| A stream of the caller, and CUDA graphs | `vx_cuda_set_stream` (merged as #2100, was #2068): launches, cuBLAS and copies on our stream, temporaries stream-ordered, a stop with a message on a wait during a capture; `gpu/test_spawn_vx_graph.py` | #1986 |
| Futures the compiler waits on | no waits are emitted; the runtime waits before a host copy, a free, or exit | #25 |
| TF32 `mma.sync m16n8k8` | WMMA m16n16k8 only | #350 |

Nothing has run on a GPU yet: the next pod runs both test files (`scripts/pod_validate.sh`).
