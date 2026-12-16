# Block-FP8 GEMM on H100 (glm-vx #10)

The first tensor-core GEMM of the model path: a block-FP8 GEMM for sm_90a written in Vx as a
`spawn on` kernel, built with `vxc --emit-ptx`. It uses TMA, an mbarrier ring, and wgmma
m64n128k32 e4m3. This is v1: correct and pipelined, and laid out so it can be tuned. It is not a
DeepGEMM clone yet. It has not run on a GPU; `gpu/test_fp8_gemm_hardware.py` is the pod test.

```
C[m, n] = sum_kb a_scale[m, kb] * b_scale[n / 128, kb] * sum_{k in block kb} A[m, k] * B[n, k]
```

| Operand | Layout |
| --- | --- |
| A | e4m3 [M, K], row-major (the activations) |
| a_scale | f32 [M, ceil(K/128)], per-token groups of 1 x 128 (DeepGEMM, SGLang W8A8 block) |
| B | e4m3 [N, K], row-major (the checkpoint's FP8 weight) |
| b_scale | f32 [ceil(N/128), ceil(K/128)], the checkpoint's `weight_scale_inv` (dequant = code * scale) |
| C | f32 or bfloat16 [M, N] |

K must be a multiple of 16, since TMA's row stride is K bytes. Other M, N and K tails are
handled. lm_head (154880 x 6144) is BF16 in the checkpoint and does not use this kernel.

## On Vx main, and the grouped GEMM of the routed experts

Vx did not merge `grid([..]) block(n)` (#2065). On main the loops give the launch shape (#2097), so
the kernels now open with `for bid in 0..G across blocks` and `for tid in 0..THREADS across
lanes(THREADS)`. Lane 0 sets up the mbarriers in a first lane loop, whose end is the block's barrier.
The race check of `across` loops needs three things from the sources:

- `ensures` clauses on the `sm90.vx` helpers. They write through addresses that the checker cannot
  see, so they say `writes_only()`, as glm-vx's other inline-PTX helpers do. Every inline asm is
  `has_side_effects`, so none is removed.
- The wgmma step is a macro (`wgmma_m64n128k32_k128!`), so its block sits in the lane loop and
  writes the lane's own `part`. This needs Vx PR "across: a pass may borrow its own tensor as &mut".
- The epilogue of `fp8_gemm.vx.in` stores through raw addresses (`st_global_f32`). The grouped
  kernel stores with plain writes `out[row][col] = ..`, and the race check proves them (see below).

`fp8_gemm_grouped_m64.vx` (from `fp8_gemm_grouped.vx.in`) multiplies the gathered rows of each
expert by that expert's weights in one launch, for prefill. `fp8_gemm_grouped_plan.vx` turns the
offsets[E + 1] into a table of 64-row tiles on the device, and `FP8GroupedGEMM` in `gpu/fp8_gemm.py`
launches both. `grouped_tiles` and `grouped_reference` are the NumPy plan and result, and
`gpu/test_fp8_gemm_grouped_hardware.py` is the GPU test. They passed on an H200 in z33, after the
fixes of b8b547b and 6c0f790.

C can be f32 or bfloat16. A uint16 `out` makes `FP8GroupedGEMM` pass it as `out_bf16` with
`bf16_out = 1`. N is a multiple of 128, so a pair of adjacent columns never runs past C. The down
projection at 18432 rows writes 226 MB in place of 453 MB.

The grouped epilogue writes C as a 2-D tensor with plain writes, which the Vx race check proves
apart:

- The plan also writes `ranges` [tiles_max, 2]: entry t stores the rows [first row, min(first row +
  64, end row)), and [0, 0) past the last entry (`grouped_ranges` in NumPy). The GEMM takes it as a
  `DisjointRanges` table (Vx #3664), so a row `ranges[t][0] + r` inside `if row < ranges[t][1]`
  fixes t. `FP8GroupedGEMM` keeps one ranges table for each tiles buffer, so `gemm()` needs a
  `plan()` with the same tiles first.
- A lane's rows are `16 * ((tid % 128) / 32) + (tid % 32) / 4` and 8 more, written as parts of tid
  that the race check follows (Vx #3670). One loop over j holds the stores of both rows.
- The `even_pitch!` macro tells LLVM that the second dimension of C is even (Vx #3668), so each
  pair of columns is one store: `cvt.rn.bf16x2.f32` and `st.global.b32` for bfloat16, and
  `st.global.v2.b32` for f32. The caller makes it true. The unused output is a [1, 2] tensor.

## Files

| File | What it is |
| --- | --- |
| `gpu/spawn/fp8_gemm/fp8_gemm.vx.in` | The kernel template, with the design notes in its header |
| `gpu/spawn/fp8_gemm/gen_fp8_gemm.py` | Writes `fp8_gemm_m64.vx`, `fp8_gemm_grouped_m64.vx` and `wgmma_m64n128k32.vx` (`--check` verifies them) |
| `gpu/spawn/fp8_gemm/sm90.vx` | mbarrier, TMA, tensormap fence, wgmma descriptor and bf16 helpers (inline PTX in `mlir!`) |
| `gpu/spawn/fp8_gemm/fp8_gemm_reduce.vx` | The split-K reduction |
| `gpu/spawn/fp8_gemm/build.sh`, `machine-sm90a.vx` | The build, into `gpu/build/spawn/fp8_gemm/`. Not part of `gpu/spawn/build.sh` |
| `gpu/fp8_gemm.py` | Host side: `plan`, `FP8GEMM`, tensor maps, `reference` / `error_bound`, and `simulate` (a NumPy replay of the kernel) |
| `gpu/runtime.py` | `encode_tensor_map_2d` (`cuTensorMapEncodeTiled`, an optional driver symbol) |
| `gpu/test_fp8_gemm.py` | Offline tests: tensor maps with a fake driver, the replay against the reference, descriptor mutations, the bound, the wrapper's launches and argument checks |
| `gpu/test_fp8_gemm_hardware.py` | H100 test. Runs the model shapes at M in {1, 7, 64, 128, 256} plus tails. Writes time, TFLOP/s, GB/s and the measured error to JSON. `scripts/pod_validate.sh` runs it on compute capability 9.0 |

## Design

**CTA and threads.** One CTA computes a `BLOCK_M x 128` tile of C over one range of 128-k blocks.
There is one variant:

- **m64**: one consumer warpgroup, 160 threads, a tile of 64 rows.

An m128 variant (two consumer warpgroups that share each B tile, 288 threads) was dropped after
the H200 refused to launch it (z33). An SM's registers are four sub-partitions of 16384, and a
CTA's 9 warps put 3 on one of them, which leaves 170 registers a thread. Since the port to
`across` loops the kernel needs about 220 (ptxas spills at 168). A `.maxnreg 224` made it compile
but not launch. A 384-thread m128 that gives the producer warpgroup fewer registers with
`setmaxnreg`, as DeepGEMM does, would fit.

Threads `0 .. 128*c - 1` are the consumer warpgroups. A warpgroup must start at a warp index that
is a multiple of 4 (PTX ISA 9.7.15.1). One producer warp follows them, and one thread of it issues
all the TMA. The CTA order is `bid = (n_tile * splits + split) * tiles_m + m_tile`, so CTAs that
read the same B tile are next to each other.

**Shared memory ring.** Each of the 4 stages holds one A box (`BLOCK_M` rows x 128 bytes) and one
B box (128 x 128 bytes). Both use 128-byte swizzle in 1024-aligned buffers
(`Tensor<i32, [..], Memory::SMEM, aligned(1024)>`). Each stage has two mbarriers:

- `full[s]`: 1 arrival plus the stage's TMA bytes.
- `empty[s]`: one arrival from lane 0 of each consumer warp.

Dynamic shared memory per variant. Vx lays the tensors out in declaration order: the A ring at 0,
the B ring after it (both 1024-aligned) and the barriers last.

| Variant | Dynamic shared | CTAs per SM |
| --- | --- | --- |
| m64 | 98,368 B | 1 |

Shared memory allows 2, but registers allow 1: at 227 a thread (232 allocated), a sub-partition
holds 2 warps, so an SM holds 8, and a second CTA of 5 warps does not fit.

**Producer loop.** For each k block:

1. Wait on `empty[s]` with parity `p ^ 1`. A fresh barrier passes this wait.
2. `mbarrier.arrive.expect_tx(full[s], bytes)`.
3. Issue two `cp.async.bulk.tensor.2d` loads, at `{k, m0}` for A and `{k, n0}` for B.

TMA fills elements outside A or B with zeros. That is the whole tail story for M, N and K: a zero
row or zero k contributes nothing, and the epilogue masks rows and columns past C.

**Consumer loop.** For each k block:

1. Load this block's three scales (`b_scale[n0/128, kb]` and `a_scale` of the thread's two rows)
   before waiting on `full[s]`, so their latency hides behind the wait.
2. Issue 4 x `wgmma.mma_async.m64n128k32.f32.e4m3.e4m3` into the REG tensor `part` (64 f32
   registers). The first step has scale-d = 0. Then `commit_group` and `wait_group 0`.
3. Lane 0 of each warp arrives on `empty[s]`.
4. Promote: `acc += part * (a_scale * b_scale)` in f32 on the CUDA cores, per 128-k block.

Waiting for 0 groups before the promotion is DeepGEMM's order too. At m64n128, the two 64-register
accumulators leave no room for a third one to keep a group in flight. The TMA loads of the next
stages are in flight meanwhile.

**Descriptors** (`sw128_desc`). The descriptor sets: start address >> 4, LBO 1 (unused for a
swizzled K-major tile one swizzle row wide), SBO 1024 (one 8-row group to the next), and swizzle
mode 1 (128B). The base offset is 0 because the buffers are 1024-aligned. Each k32 step adds 32
bytes (+2 encoded), the way DeepGEMM and CUTLASS advance inside a swizzle row. Warpgroup g's A
starts 8192 * g bytes in.

**Epilogue.** Register `4j + q` of a thread holds row `16*warp + lane/4 + 8*(q >> 1)` and column
`8j + 2*(lane%4) + (q & 1)` (PTX ISA 9.7.15.5.2). It is stored as f32, or as bfloat16 via
`cvt.rn.bf16.f32`, masked to `row < M` and `col < N`.

**Split-K** (decode). M = 1 and N = 2048 is only 16 tiles. `plan` splits K until the CTAs fill
the GPU's CTA slots (132 SMs x CTAs per SM), with at least 2 k blocks per split. It picks the best
wave efficiency, then the fewest splits. Each split writes f32 partials to its own
`[splits, M, N]` slice. `fp8_gemm_reduce.vx` sums them in order, so the result is deterministic,
and writes f32 or bf16. The plans at the model's shapes:

| M, N, K | Variant | Splits | Grid |
| --- | --- | --- | --- |
| 1, 2048, 6144 | m64 | 8 | 128 |
| 1, 576, 6144 | m64 | 24 | 120 |
| 1, 6144, 2048 | m64 | 2 | 96 |
| 1, 12288, 6144 | m64 | 1 | 96 |
| 1, 6144, 12288 | m64 | 5 | 240 |
| 128, 2048, 6144 | m64 | 4 | 128 |
| 256, 2048, 6144 | m64 | 2 | 128 |
| 256, 12288, 6144 | m64 | 1 | 384 |

**Tensor maps in global memory.** Vx has no `CUtensorMap` kernel parameter (`.param .align 64`),
so the host passes the two maps in device memory instead. `FP8GEMM.tensor_maps` encodes them with
`cuTensorMapEncodeTiled`:

- uint8 elements, box {128, rows}, 128-byte swizzle, L2 promotion 256B, out-of-bounds fill zero.
- A's map at byte 0 and B's at byte 128 of one 256-byte allocation, so each is 64-byte aligned.
- They are uploaded with a blocking copy and cached by (A, B, shape, variant).

PTX allows the `tensorMap` operand of `cp.async.bulk.tensor` to be the generic address of a map
in `.global` memory (PTX ISA 5.5.8 "Tensor-map"). But the tensormap proxy is *not* acquired from
the generic proxy at kernel start (PTX ISA 8.9.4, "Memory synchronization"). The CUDA programming
guide (4.12.2.2) therefore fences a map in global memory once per thread block, with system scope
because the host wrote it, before first use. The producer thread is the only reader of the maps,
so it runs `fence.proxy.tensormap::generic.acquire.sys [map], 128` on each one, then
`prefetch.tensormap`.

That fence needs PTX ISA 8.3. A vxc without Vx PR #2002 (on main now) pins sm_90a to 8.0. ptxas reports `Feature 'fence.proxy
with unidirection proxy fence' requires PTX ISA .version 8.3`. So `build.sh` passes
`build_kernel.sh --ptx-version 8.3`:

- It raises the `.version` line and changes nothing else, since PTX 8.3 accepts every 8.0
  instruction.
- The manifest records `ptx_version: {vxc: 8.0, raised_to: 8.3, vxc_ptx_sha256}`.
- PTX 8.3 needs a CUDA 12.3 or newer driver.

#2002 makes vxc emit PTX 8.3 for sm_90a, so with a current vxc the flag changes nothing; it stays
for older builds. A `CUtensorMap` parameter would remove the fence altogether.

Rules for the maps:

- Rewrite a map only between launches that read it.
- Upload maps outside a CUDA graph capture. Call once before capturing, so the cached maps
  already exist.
- Never write a map from a kernel or from an async copy on another stream without
  `fence.proxy.tensormap` on both sides.

## Numerical contract

Each block's sum of e4m3 products is exact in f64. A product has at most 8 significant bits,
between 2^-18 and 2^17.6, so 128 of them need fewer than 53 bits. `reference` is therefore the true
C up to f64 rounding of the scale products.

Hopper's FP8 wgmma does not accumulate in full f32. DeepSeek-V3 (arXiv 2412.19437, section 3.3.2)
measured "around 14 bits", which is why the kernel promotes to f32 every 128 k, as DeepGEMM does.
The bound used for every element is:

```
|C_kernel - C| <= EPS_MMA * sum_kb |s_kb| S_kb
                + (KB + splits + 2) * 2^-24 * sum_kb |s_kb| (|P_kb| + EPS_MMA * S_kb)
                [+ 2^-8 * (|C| + bound) for bf16 output]

where
  EPS_MMA = 2^-9
  s_kb    = a_scale * b_scale
  P_kb    = the block's exact sum
  S_kb    = sum_k |a_k b_k|
```

Where EPS_MMA comes from: each 128-k block is 4 k32 steps, and each step sums 32 products and adds
them to the running block sum. With at most 8 roundings, each at most 2^-13 of a partial sum
bounded by S_kb, it would be 8 x 2^-13 = 2^-10. The H200 measured more (z33): in the grouped
GEMM's down projection (K = 256, 18432 rows), 24 of 113M elements were up to 1.31 times that
bound, and the 2304-row case reached 1.0. With K = 256 there are only two blocks, so the f32 term
adds almost no slack. The tensor core may also cut a step's products when it aligns them. So
EPS_MMA is set from the hardware: 2^-9, 1.5 times the largest measured.

The second term covers the f32 rounding of `s`, of `part * s`, of the accumulation and of the
split-K sums. The bf16 term is round-to-nearest-even with 8 significant bits.

`gpu/test_fp8_gemm.py` checks the bound against two emulated accumulators:

- It holds for one that keeps 14 bits, truncated, at every step and every accumulation.
- It fails for one that keeps 9 bits, so the bound is not vacuous.

The hardware test records `effective_eps_mma`, the measured max |err| / sum |s| S. This is the
H100's actual accumulation precision for these data.

## PTX ISA sections relied on

- **9.7.15.1:** a warpgroup is 4 contiguous warps whose first warp index is a multiple of 4.
- **9.7.15.5.1 / 9.7.15.5.1.2:** the shared-memory matrix layouts (128B swizzle, K-major) and the
  matrix descriptor format.
- **9.7.15.5.2:** the register fragment of D for m64nNk32 .f32.
- **9.7.15.7.1-3:** `wgmma.fence`, `commit_group`, `wait_group`.
- **9.7.15.5 (e4m3 rows):** `.e4m3` wgmma takes K-major A and B only, with no imm-trans.
- **5.5.8:** the tensor-map (128 bytes; `.param`, `.const` or `.global`).
- **8.9.4:** the tensormap proxy is not acquired at kernel start.
- **`fence.proxy.tensormap::generic` (PTX 8.3+)** and `prefetch.tensormap`.
- **`cp.async.bulk.tensor`** (the tile mode, `.mbarrier::complete_tx::bytes`). A shared::cta
  address is a valid shared::cluster address of the executing CTA.
- **mbarrier:** `init`, `arrive`, `arrive.expect_tx`, `try_wait.parity`, and
  `fence.mbarrier_init`.
- **`cvt.rn.bf16.f32`.**
- **cuda.h `cuTensorMapEncodeTiled`:** the host map 64-byte aligned, the global address 16-byte
  aligned, strides a multiple of 16, a box row a multiple of 16 bytes and at most the swizzle span.

## Vx PRs required

Built with a vxc made from Vx `c041a98d` (main with #1989, sm_90a) merged with these PRs. Since
then #1995, #1996 and #2058 are on Vx main (#2058 replaced #1991: same commits, checked with
`git range-diff`), and #2065/#2066 replaced #1972/#1974:

| PR | What it gives this kernel |
| --- | --- |
| #1954, #1960, #1961, #1962, #1972, #1974 | The earlier spawn fixes and launch shapes, as for the 25 kernels |
| #1991, through 2731ec40 | REG tensors, with allocas in the entry block |
| #1995 | Dynamic shared memory over 48 KiB; `dynamic_shared_bytes` in the manifest |
| #1996 | `aligned(N)` and the machine file's `alignment:` |

This is the scratchpad worktree `vxfp8`. Its two merges on top of the earlier `vxreg` merge
resolve conflicts in `abi.md`, `fleet/README.md`, `cuda_dispatch.cpp` (launch shape plus dynamic
shared size), `diagnostic.rs`, `VxLowering.cpp` and the error index.

The 25 sm_80 spawn kernels with this vxc:

- #1995 and #1996 change none of them.
- 2731ec40, the alloca move in #1991, reorders instructions in 10 of them: bf16_matmul,
  fp8_matmul, gemm_f32, index_scores, int4_matmul, int4_matvec, mla_merge, mla_partial,
  softmax_rows, topk.
- 5 of those 10 differ only in instruction order. All 25 still assemble with 0 spills, and
  registers are the same except topk, which goes from 38 to 32.

## Numbers

ptxas (CUDA 13.1, `-arch=sm_90a -v`), with a vxc from Vx main `7608e6f7` (which has #1995, #1996,
#2002 and #2058) merged with the #2065-#2068 launch stack and #2064. The vxc of `c041a98d` gives
the same registers, stack and shared memory for this source.

| Kernel | Registers | Stack | Spills | Dynamic shared | Block | SASS |
| --- | --- | --- | --- | --- | --- | --- |
| `fp8_gemm_m64` | 158 | 0 | 0 | 98,368 B | 160 | 19,840 B (1,240 instructions) |
| `fp8_gemm_reduce` | 32 | 0 | 0 | 0 | 256 | 3,712 B (232 instructions) |

The kernel has no `__local_depot`. These numbers are from before the port to `across` loops:
with Vx main and the grouped GEMM's changes, ptxas gives `fp8_gemm_m64` 227 registers and
`fp8_gemm_grouped_m64` 230, with no spills (see the grouped GEMM section).

GPU numbers have not been measured: there was no H100 here. `scripts/pod_validate.sh` on an
H100 writes `fp8_gemm_hardware.json` with time, TFLOP/s and GB/s per shape.

## Vx findings

**The kernels no longer build with Vx main.** Since Vx #2097 the `across` loops give the launch
shape, and `spawn on(Topology::Device) grid(..) block(..)` no longer parses ("Unexpected token
Identifier(\"grid\")"; checked with 4ecbecb9, a9d832fd and 60fea665). The port to `across` loops
waits on declared writes for `mlir!` blocks (Vx #252, design in Vx
`docs/discussions/mlir_declared_writes_in_across.md`). The race proof refuses a call in an
`across` loop whose `mlir!` body may write ("the call to `fence_barrier_init` may write through an
argument, and the checker does not read its body"). A pure one such as `bf16_bits` is accepted, and
`writes_only()` with no tensors is built: the two fences and `prefetch.tensormap` in sm90.vx can
say it now (`ensures writes_only()` on the fn and `ensures : [writes_only()]` on its `mlir!` block;
scalar arguments only, Vx E8007). The mbarrier init and arrive and the TMA loads write shared
memory through an address, and wgmma reads it, so they need the tensor form. `scripts/pod_validate.sh` leaves the GEMM out until then. The numbers above are from the last
vxc that built it.

1. **No longer happens (checked on Vx 60fea665):** the same code with `across` loops (blocks, then
   `for tid in 0..64 across lanes`) compiles for sm_90a. The old repro's syntax no longer parses.
   It was: **two `if` statements in a row in a spawn region fail with E3048.** The first `if` is reported
   as "this `if` has no `else`, so it has no value". The same code in a host function compiles.
   This happens with the old vxc too. Repro (`--machine` any GPU machine file, `--emit-ptx`):

   ```
   pub fn repro(out: &mut Tensor<f32, [?], Memory::HBM>, n: i32) -> void {
     spawn on(Topology::Device) grid([1]) block(64) {
       let tid: i32 = thread_id();
       let mut i: i32 = 0;
       if tid == 32 {
         i = n;
       }
       if tid < 32 {
         out[tid as i64] = i as f32;
       }
     }
     return;
   }
   ```

   A statement between the two `if`s, or an `else`, avoids it. The kernel uses `else`.
2. **No longer happens (checked on Vx 60fea665):** in a lane loop, `::fill(0.0)` of a 64-element
   REG tensor, a `while` that adds into it and a store loop give 96 registers, no stack and no
   `.local` on sm_90a. It was: **`Tensor<f32, [64], Memory::REG>::fill(0.0)` stays a loop with a variable index.** That puts
   the tensor in local memory: 528 bytes of stack, and every promotion goes through `ld.local`. A
   `for r in 0..64 { acc[r] = 0.0; }` loop is unrolled and fixes it. `::fill` of a REG tensor
   should unroll, or be refused, like any other variable index (E6033).
3. **Fixed by 1341c84c (in #2058):** #1995's views no longer kept declaration order once
   2731ec40 was merged. 2731ec40 moves each late alloca to `entry.begin()` in walk order, which reverses them. #1995 then lays the views
   out in that reversed order. Here the barriers (declared last) land at offset 0, B at 1024 and A
   at 66560, which wastes 960 bytes of padding. It is harmless for this kernel, which takes each
   tensor's address. The fix is to move each slot after the previous one.
4. **Fixed by #2002:** vxc wrote PTX 8.0 for sm_90a, and `fence.proxy.tensormap` needs 8.3 (the
   `--ptx-version` workaround above). The asks that remain, in order:
   - a `CUtensorMap` kernel parameter (`.param .align 64 .b8 [128]`), which removes the fence;
   - `setmaxnreg`.
5. **Fixed by #2064 (Vx #2061): over 48 KiB of shared memory declared after a loop crashed
   vxc** (SIGSEGV in "Lowering Vx to Standard"; Vx #1995 together with #2058, the register tensors:
   plain main before #2058 compiles it). Two shared tensors that are both used, after a `for` or `while` in the spawn body, are
   enough. The kernel declares its shared tensors before the accumulator loop, which avoids it;
   with #2064 the other order gives the same PTX. The repro:

   ```vx
   pub fn k() -> void {
     spawn on(Topology::Device) {
       for _r in 0..1 {
       }
       let mut ring = unsafe { Tensor<i32, [16384], Memory::SMEM>::uninit() };
       let mut bars = unsafe { Tensor<i32, [1], Memory::SMEM>::uninit() };
       ring[0] = 0;
       bars[0] = 0;
     }
     return;
   }
   ```

## What is left for DeepGEMM-level speed

The Vx asks are filed: setmaxnreg (Vx #2989), a `CUtensorMap` kernel parameter (#2990), clusters
and TMA multicast (#2991), persistent kernels with a tile scheduler (#2992), and a bf16 store with
`stmatrix` or TMA (#2993).

- **setmaxnreg** (producer about 40, consumers 232). Then m64n256 or two m64n128 accumulators can
  keep one wgmma group in flight while the previous block is promoted, and BLOCK_N = 256 halves
  the A traffic per FLOP.
- **TMA multicast across a 2-CTA cluster** for the shared operand, and a persistent grid with a
  tile scheduler (stream-K for decode) in place of split-K plus a second launch. 256 x 12288
  currently runs 1.45 waves.
- **A TMA-loaded a_scale** in shared memory (DeepGEMM keeps it MN-major), so scale loads do not
  sit in the consumer's instruction stream. The epilogue also needs work: `stmatrix` or a TMA
  store of bf16, not 2-byte scattered stores.
- **Prefill sizes (M = 1k-16k):** BLOCK_M = 128 x 2 warpgroups, larger stages and a tuned stage
  count.
- **On the host side:** maps cached per buffer are fine for resident decode. A changing activation
  pointer needs `cuTensorMapReplaceAddress` or an in-kernel `tensormap.replace`, so as not to
  re-upload.
- **Measure, then tune**, against DeepGEMM on the same H100: issue #10's bar is 90%.

## Build and test

```
VXC=<vxc> PTXAS=/usr/local/cuda/bin/ptxas gpu/spawn/fp8_gemm/build.sh
python -m pytest -q gpu/test_fp8_gemm.py                    # any machine
OMP_NUM_THREADS=16 python -m pytest -q gpu/test_fp8_gemm_hardware.py   # H100; JSON in gpu/build/
```

The pod's toolchain bundle (vxc 390c2534) lacks these PRs. Build the vxc on the pod from Vx main
(which has #2058 and #2002) with the launch stack #2065-#2068 and #2064, or bring its PTX: the
PTX is portable, and only `build.sh`'s checks need vxc. A vxc run from its cargo target directory
(not an installed bundle with `stdlib/` and `lib/` beside `bin/`) needs
`VX_STD_PATH=<Vx>/stdlib/std:<Vx>/stdlib`, and for `--library` builds a full `cargo build` and
`VX_RUNTIME_LIB_DIR=<target>/release`.
