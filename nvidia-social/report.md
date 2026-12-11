# glm-vx on 8×H200: numbers and kernels for the talk

Prepared 2026-12-10 for "Zero Hand-Written PTX: Serving GLM at SGLang Speed on H200 with Vx".

Model: GLM-5.3 (`zai-org/GLM-5.3`, block FP8). Hardware: 8× H200 SXM 141 GB with NVLink, on Nebius. Both
engines use tensor parallelism 8 (`--tp 8`) on all 8 GPUs.

## 1. Headline: batch-1 decode is faster than SGLang

| Workload (one request at a time) | glm-vx, time per output token | SGLang 0.5.22, time per output token | glm-vx's lead |
|---|---|---|---|
| 1k in / 1k out (InferenceX client, 2 Dec) | **8.06 ms** (124.1 tok/s/user) | 9.18 ms (108.9 tok/s/user) | 12% less time per token |
| 1000 in / 1000 out (SGLang's own client, 19 Nov) | **8.55 ms** | 9.18 ms | 7% less |
| ShareGPT, 50 conversations (SGLang's own client, 19 Nov) | **8.34 ms** | 9.00 ms | 7% less |
| 8k in / 1k out (InferenceX client, 2 Dec) | **8.89 ms** (112.5 tok/s/user) | not run at 8k: 9.18 ms at 1k, 9.43 ms at 32k | faster than SGLang at both 1k and 32k |

How to say it on a slide: **"7–12% less time per output token than SGLang at batch 1, with the same 8 GPUs, the
same TP8 and the same FP8 weights."**

### Setup of each run

- **glm-vx, 2 Dec** (`data/2026-12-02-glm-vx-batch1-8xh200.log`):
  - Build: glm-vx main `cabed44` with Vx `8b955de6e`. The server is `glm-vx-serve`, the host program written in Vx.
  - Command: `glm-vx-serve --tp 8 --max-context 65536 --token-budget 66560 --prefill-chunk 2048 --prefill-rows 2048`.
  - Client: InferenceX `b4e8310398f2` `fixed_seq`, random lengths with range ratio 0.8, 10 prompts, concurrency 1.
  - Machine: driver 580.196.07.
  - Correctness: 10 of 10 replies were token-identical to glm-vx's Python reference engine.
- **glm-vx, 19 Nov** (`evidence/h200-20261119-z27d`): Python host `glm_vx.server --tp 8` running the same Vx kernels
  (device decode, `moe_mma`, `fuse_mla_q`). Measured with `sglang.benchmark.serving`, the same client and workloads
  as the SGLang run. This is the strictest like-for-like comparison.
- **SGLang, 18 Nov** (`evidence/h200-20261118-z6`):
  - Version and flags: SGLang 0.5.22 `--tp 8 --kv-cache-dtype bfloat16 --mem-fraction-static 0.8 --random-seed 0`.
  - No speculative decoding (SGLang's default); `NCCL_NVLS_ENABLE=0`.
  - Workload W1: random 1000/1000 tokens with range ratio 1.0, 64 warmup requests, `--flush-cache`.
  - Machine: another Nebius 8×H200 VM of the same type.

### Caveats

- **The batch-1 numbers are from 2 Dec and 19 Nov.** A batch-1 rerun on 10 Dec, on today's main, did not produce
  results: the model files were deleted mid-job, an infrastructure problem unrelated to glm-vx.
- **SGLang was measured without MTP (speculative decoding).** With MTP, SGLang reaches 2.2–3.9 ms per token. The claim
  is about plain batch-1 decode.
- **The 2 Dec client differs from SGLang's.** InferenceX's range ratio 0.8 gives 800–1000-token prompts, while
  SGLang's W1 is exactly 1000. That is why the 19 Nov same-client rows are in the table too.

## 2. Time to first token: still behind (don't claim it)

| Prompt | glm-vx | SGLang 0.5.22 |
|---|---|---|
| ~1k | 0.25 s (2 Dec) | 0.089 s |
| ~8k | 9.45 s (2 Dec), now **1.55 s** (10 Dec, main `f4e9b6d`) | not run |
| 32k | not run | 2.62 s |

The 10 Dec figure comes from the batching server (`--batch 16`) at one request, using the newer tensor-core MLA
prefill. It is 6× better than on 2 Dec, but glm-vx's prefill is still slower than SGLang's. That makes it a
future-work item, not a claim.

## 3. Accuracy

GSM8K, 5-shot, first 200 test questions, greedy decoding:

| Engine | Score |
|---|---|
| glm-vx, 10 Dec (batching server, 16 concurrent) | 0.915 |
| glm-vx, 19 Nov (batch 1) | 0.920 |
| SGLang 0.5.22, same script | 0.915 |
| SGLang 0.5.22, its own runner | 0.935 |

The precision matches SGLang's: FP8 where SGLang uses FP8, and nothing lower (no FP4).

## 4. Not claimed: batched throughput and MTP (future-work slide)

InferenceX 8k/1k on 10 Dec, glm-vx main `f4e9b6d`, `glm-vx-serve --tp 8 --batch 16`
(`data/2026-12-10-glm-vx-batched-8xh200.log`):

| Concurrent requests | tok/s/GPU | tok/s/user | TTFT median |
|---|---|---|---|
| 4 | 157.0 | 38.0 | 1.55 s |
| 8 | 236.1 | 28.7 | 1.61 s |
| 16 | 315.3 | 18.6 | 1.62 s |

- **Batching:** 5.4× the throughput per GPU of 2 Dec's unbatched server (58.5 tok/s/GPU). SGLang's published
  InferenceX figure for GLM-5 is 788 tok/s/GPU at 30 tok/s/user, about 3× ahead; its parallel setup there may differ.
- **MTP (`--mtp 3`, batch 1):** 100.5 tok/s/user. That is no faster than glm-vx's plain batch-1 decode (112.5), and
  far from SGLang's MTP.
- **One request on the batching server:** 48.7 tok/s/user. Single requests should be routed to the batch-1 decode
  step instead.

## 5. Kernels: Vx source, the hand-written PTX it replaced, and the PTX the compiler emits

### 5.1 MoE down projection: 48 lines of Vx beat 408 hand-written PTX instructions

**What it computes.** In every decode step, each of GLM-5.3's 75 MoE layers runs this kernel once. It computes one
TP8 rank's share of the routed experts' down projection:
- 6144 output rows and an expert width of 256;
- 9 experts (the 8 routed ones plus the shared one);
- FP8 E4M3 weights, f16 activations and f32 sums.

A block takes 16 rows and a warp takes one expert.

**Hand-written PTX** ([`fp8_moe_mma16_down_at.vx`](https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_mma/fp8_moe_mma16_down_at.vx#L40),
function `down_mma_warp`, generated by [`gen_moe_mma.py`][gen_moe_mma.py]). The whole warp body is
one `llvm.inline_asm` string of 408 PTX instructions (11.6 KB on one line), and LLVM cannot see inside it. An
excerpt:

```
ld.global.nc.L1::no_allocate.v4.u32 {a0, a1, a2, a3}, [$1+0];
...
abs.f32 m, x0; abs.f32 t, x1; max.f32 m, m, t; abs.f32 t, x2; max.f32 m, m, t; ...   // every lane, 32 values
...
mov.b32 {lo, hi}, a0; cvt.rn.f16x2.e4m3x2 u0, lo; cvt.rn.f16x2.e4m3x2 u1, hi;
mov.b32 {lo, hi}, a4; cvt.rn.f16x2.e4m3x2 u2, lo; cvt.rn.f16x2.e4m3x2 u3, hi;
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {c0, c1, c2, c3}, {u0, u2, u1, u3}, {b0, b1}, {c0, c1, c2, c3};
```

**Vx** ([`fp8_moe_vxmm16_down_at.vx`, line 96](https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_mma/fp8_moe_vxmm16_down_at.vx#L96)). The tensor-core work is one matmul between a tile
of FP8 weights read straight from HBM and the activations in shared memory:

```rust
acc[w] = (down[tile[w]] as f32) @ (xs[w] as f32);
```

**The PTX the compiler emits for that line** (`kernels/moe-down/vx-matmul.compiler.ptx`, around line 380). These are
the instructions the expert chose by hand: 16-byte non-coherent loads, the FP8-to-f16x2 unpack and the same
`mma.sync`. The compiler adds an `ldmatrix.trans` for the activations:

```
ld.global.nc.v4.b32   {%r95, %r96, %r97, %r98}, [%rd81];
ld.global.nc.v4.b32   {%r99, %r100, %r101, %r102}, [%rd81+2048];
...
cvt.rn.f16x2.e4m3x2   %r103, %rs10;
cvt.rn.f16x2.e4m3x2   %r104, %rs18;
cvt.rn.f16x2.e4m3x2   %r105, %rs11;
cvt.rn.f16x2.e4m3x2   %r106, %rs19;
ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r107, %r108}, [%rd11];
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
    {%r110, %r111, %r112, %r113},
    {%r103, %r104, %r105, %r106},
    {%r107, %r108},
    {%r109, %r109, %r109, %r109};
```

**Measurements:**

| | Hand-written PTX | Vx `@` |
|---|---|---|
| Kernel time on one H200, median of 10 rounds [fastest, slowest] | 13.61 µs [13.47–14.42] | **11.90 µs [11.66–12.22]** (0.874×) |
| Decode step, graph replay median of 500 | 1.7376 ms | **1.6786 ms (−3.4%)** |
| Registers (ptxas 13.1, sm_90a) | 72 (the cap set by `.maxnreg 72`) | **52** |
| Spills | 136 B stored, 124 B loaded | **none** |
| Tensor-core instructions (SASS `HMMA`) | 16 | 16 |
| Executed instructions (ncu, earlier build) | baseline | **37% fewer** |
| Static SASS instructions | 688 | 736 |
| Shared memory | 576 B | 42,176 B |

- **Kernel timing:** `docs/benchmarks/2026-11-20-h200-moe-down/`, at the TP8 shape, after an L2 flush.
- **Decode-step timing:** this week's A/B on one H200 (Vx `8b955de6e`), on a 12-layer slice of one TP8 rank of
  GLM-5.3 after an 8k-token prompt.
- **Registers, spills and SASS:** measured today. Run `ptxas -arch=sm_90a -v` on the two `.ptx` files in
  `kernels/moe-down/` to reproduce them.

**Why it is faster.**
- The hand-written kernel holds everything in registers. Under its 72-register cap it spills to local memory.
- Every lane of the hand-written kernel computes the activations' max and scale over its own copy of 32 values: 69
  `FMNMX` and 67 `FMUL` in its SASS.
- The Vx kernel converts the activations to f16 once per block, into shared memory: 6 `FMNMX` and 22 `FMUL`. That
  design was a few lines of Vx. In the PTX string it would have been a rewrite.
- The Vx kernel's static SASS is a little longer. The gain is in executed instructions and in having no spills.

**What to disclose.**
- The routing step (which of the 9 experts this warp takes) is still a small PTX helper, `slot_of_rank_warp`, in
  both kernels: about 45 instructions of shuffles, a ballot and a `bfind`.
- Five plain-Vx versions of that helper were timed, and all were slower. The four from November were 1–3 µs slower
  per kernel; this week's `lanes::argmax` version was 0.4–0.8% slower. A sixth version, using `lanes::max`, is
  written but not yet timed.
- The Vx kernel is opt-in (`--moe-mma vx16`). It becomes the default after an 8-GPU GLM-5.3 batch-1 and GSM8K run.
- The flag and the kernel are both on main.

### 5.2 Top-k vote: the compiler deletes work the PTX hid (from the November blog post)

The top-k kernels count how many lanes of a warp have a flag set, with a ballot and then a `popc`. Some callers only
ask whether the count is above zero. Inside inline asm, LLVM could not see that, so the `popc` and a predicate
round-trip stayed.

**Hand-written PTX:**
```
{ .reg .pred q; .reg .b32 m; setp.ne.s32 q, $1, 0; vote.sync.ballot.b32 m, q, -1; popc.b32 $0, m; }
```

**Vx** ([`topk_common.vx`, `count_lanes`](https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/topk_common.vx#L33)).
These are MLIR ops in an `mlir!` block, with no PTX text. The kernels that use it are
[`topk_mb_write_at.vx`][topk_mb_write_at.vx], [`topk_mb_list_at.vx`][topk_mb_list_at.vx] and the
`topk_select_ilp_at` kernels generated by [`gen_topk_hist.py`][gen_topk_hist.py].

**Disclose:** these top-k kernels belong to the Python engine. `glm-vx-serve` selects its top-k with
[`topk_select_bitmap_at.vx`][topk_select_bitmap_at.vx], which has no inline PTX and doesn't use this helper. The
example shows the compiler at work, not a kernel on the path the numbers in §1 came from.
```
%q = llvm.icmp "ne" %p, %z : i32
%b = nvvm.vote.sync ballot %m, %q -> i32
%r = llvm.intr.ctpop(%b) : (i32) -> i32
```

**PTX before and after**, at one caller in `topk_mb_write_at`:
```
// before (asm): the flag goes from a predicate to an integer and back, and the popc stays
selp.b32          %r69, 1, 0, %p3;
add.s32           %r262, %r68, %r69;
{ .reg .pred q; .reg .b32 m; setp.ne.s32 q, %r262, 0;
  vote.sync.ballot.b32 m, q, -1; popc.b32 %r261, m; }
setp.lt.s32       %p133, %r261, 1;

// after (ops): LLVM sees that "count > 0" is "ballot != 0"
or.pred               %p153, %p2, %p3;
vote.sync.ballot.b32  %r325, %p153, -1;
setp.eq.b32           %p154, %r325, 0;
```

**SASS: from 8 instructions to 4.**
```
// before                                         // after
SEL        R17, RZ, 0x1, !P3 ;                    PLOP3.LUT  P2, PT, P3, P1, PT, 0xa8, 0x0 ;
SEL        R10, RZ, 0x1, !P1 ;                    VOTE.ANY   R16, PT, P2 ;
IMAD.IADD  R10, R17, 0x1, R10 ;                   ISETP.NE.U32.AND P2, PT, R16, RZ, PT ;
ISETP.NE.AND P2, PT, R10, RZ, PT ;                @!P2 BRA   0x640 ;
VOTE.ANY   R11, PT, P2 ;
POPC       R11, R11 ;
ISETP.GE.AND P2, PT, R11, 0x1, PT ;
@!P2 BRA   0x670 ;
```

Across the top-k kernels this removed 16 `POPC` from the SASS. `topk_mb_write_at` went from 834 to 796 SASS
instructions. In `topk_mb_list_at`, spill traffic fell from 80 to 16 bytes, though that kernel's SASS grew by 34
instructions.

Source: <https://vxlang.org/blog/handing-the-ptx-back-to-the-compiler.html>.

### 5.3 wgmma GEMM: Hopper's hardest instruction, now with identical machine code (new this week)

The November blog post said wgmma had to stay as asm. It doesn't any more.

**Before** (main, [`wgmma_m64n128k32.vx`][wgmma_m64n128k32.vx], generated by [`gen_fp8_gemm.py`][gen_fp8_gemm.py]
and included by [`fp8_gemm_m64.vx`][fp8_gemm_m64.vx], [`fp8_gemm_grouped_m64.vx`][fp8_gemm_grouped_m64.vx] and
[`fp8_gemm_grouped_loop_m64.vx`][fp8_gemm_grouped_loop_m64.vx]): six inline-asm blocks.
- Each `wgmma.mma_async` named its 64 accumulator registers by hand, through 131 operand constraints: 64 outputs, 64
  tied inputs, two descriptors and a scale flag.
- Even the `wgmma.fence` carried 128 constraints, only to stop LLVM from moving the accumulators across it.

```
%w0 = llvm.inline_asm has_side_effects "{ .reg .pred p; setp.ne.b32 p, $66, 0;
  wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {$0, $1, $2, ... $63}, $64, $65, p, 1, 1; }",
  "=f,=f,=f,=f, ... (131 constraints)" ...
```

**After** (on main since [commit `78de6ba`](https://github.com/vx-lang/glm-vx/commit/78de6bab11594eb3aff5140a64798257ce167084)): MLIR's NVVM ops, emitted by
`gen_fp8_gemm.py`. The accumulator
is one struct value that flows from op to op, which keeps the order without the constraint wall:

```
nvvm.wgmma.fence.aligned
%w0 = nvvm.wgmma.mma_async %ad0, %bd0, %s63, #nvvm.shape<m = 64, n = 128, k = 32>,
        D [<f32>, #nvvm.wgmma_scale_out<zero>], A [<e4m3>, #nvvm.wgmma_scale_in<one>, <row>],
        B [<e4m3>, #nvvm.wgmma_scale_in<one>, <col>] : ...
%w1 = nvvm.wgmma.mma_async %ad1, %bd1, %w0, ...
%w2 = nvvm.wgmma.mma_async %ad2, %bd2, %w1, ...
%w3 = nvvm.wgmma.mma_async %ad3, %bd3, %w2, ...
nvvm.wgmma.commit.group.sync.aligned
nvvm.wgmma.wait.group.sync.aligned 0
```

**Result: byte-identical SASS** in all three FP8 GEMM kernels.

| GEMM kernel | SASS instructions |
|---|---|
| `fp8_gemm_m64` | 1528 |
| `fp8_gemm_grouped_m64` | 624 |
| `fp8_gemm_grouped_loop_m64` | 896 |

- `fp8_gemm_m64` was checked again today with ptxas 13.1 and nvdisasm, comparing
  `kernels/wgmma/fp8_gemm_m64.hand-asm.ptx` with `kernels/wgmma/fp8_gemm_m64.nvvm-ops.ptx`. Both use 227 registers.
- The generated file went from 618 to 363 lines.

**What to disclose.** MLIR's NVVM lowering itself prints `wgmma.mma_async` as an inline-asm block in the PTX: its
PTX builder writes the text. That text is written by the compiler, not by us. The fence, commit and wait become
ordinary intrinsics.

This one shows the compiler matching an expert on the hardest instruction. It does not beat one.

## 6. Where hand-written PTX is left, and why

**History.**
- **Before November:** 99 pieces of hand-written PTX in 25 kernel files.
- **At `f4e9b6d`** (where the 10 Dec numbers ran): 26 places in 17 kernel files, plus 4 probe files.
- **On main now:** 18 places in 14 kernel files, plus the 4 probe files.
- **Kept on purpose:** each place left on main is one where the compiler's version measured slower on an H200.
  All of them, and every kernel already swapped, were timed in one run on 11 Dec (the table after this one).

No kernel is written entirely in PTX: all 76 kernels `glm-vx-serve` launches are Vx source files (the full list,
with links, is in §10). Eight of them contain inline PTX at `f4e9b6d`. By path:

| Path | Kernel | Inline PTX at `f4e9b6d` (measured) | On main now | Why it stays |
|---|---|---|---|---|
| Batch-1 decode | [`fp8_moe_mma16_down_at.vx`][fp8_moe_mma16_down_at.vx] (the default MoE down) | whole warp body + routing helper | same | replaced by the next row once `vx16` is the default |
| Batch-1 decode | [`fp8_moe_vxmm16_down_at.vx`][fp8_moe_vxmm16_down_at.vx] (`--moe-mma vx16`) | routing helper, ~45 instructions | same | Vx has no ballot or `bfind` yet; the five timed plain-Vx versions were 0.4% to 27% slower (the best, 0.7% on 11 Dec) |
| Batch-1 decode | [`index_scores_mma_hist_at.vx`][index_scores_mma_hist_at.vx] | whole warp body | 1 line, `mov.u32 %laneid` | as an op, LLVM moves the lane id out of the loop: 1.9% slower at 30k context, the same at 8k (11 Dec) |
| Prefill | [`index_scores_chunk_at.vx`][index_scores_chunk_at.vx] | 1 line, `%laneid` | none | |
| Prefill, batched decode | [`fp8_gemm_grouped_m64.vx`][fp8_gemm_grouped_m64.vx], [`fp8_gemm_grouped_loop_m64.vx`][fp8_gemm_grouped_loop_m64.vx] | 6 wgmma blocks ([`wgmma_m64n128k32.vx`][wgmma_m64n128k32.vx]) + `mbarrier.init` ([`sm90.vx`][sm90.vx]) | `mbarrier.init` only, 1 line | as an op: +2 to 3 registers; the batched GEMM 5.6% slower, the prefill GEMM 0.2% (11 Dec) |
| Batched decode | [`index_scores_mma_hist_slots_at.vx`][index_scores_mma_hist_slots_at.vx] | whole warp body | same | as NVVM ops, `%laneid` too: 3.7% slower (11 Dec) |
| MTP verify | [`index_scores_mma_hist_rows_at.vx`][index_scores_mma_hist_rows_at.vx] | whole warp body | same | as NVVM ops, `%laneid` too: 3.0% slower (11 Dec); the same warp body as `index_scores_mma_at`, which was 4% slower as ops (same instruction count, another order) |

So on main now, with `--moe-mma vx16`, **the batch-1 decode step has two small pieces of hand-written PTX
left**: the routing helper and one `mov.u32 %laneid`. The 8×H200 numbers in §1, though, ran on main with the PTX
versions.

**Every swap, measured (one H200, 11 Dec).** Is every kernel written in Vx as fast as its hand-written PTX? Yes
wherever the server runs the Vx version. No for the four pieces main keeps as PTX, which is why they stay.

Method: three builds of the same sources by the same compiler, which differ only in these kernels:
- **all-PTX:** each converted kernel's hand-written PTX put back from git;
- **main;**
- **all-Vx:** the four pieces main keeps as PTX, written as Vx.

Each kernel was timed in the pass that runs it, in a 12-layer proxy of one TP8 rank: 8k and 30k decode, prefill,
batch 16 and MTP 3. nsys gave every launch's time, and each build ran twice. All three builds wrote the same tokens
and logits in every pass. Kernels that are the same in all three builds differ by a median of 0.2–0.3%.
Data, scripts and caveats: [`docs/benchmarks/2026-12-11-h200-ptx-vs-vx`](../docs/benchmarks/2026-12-11-h200-ptx-vs-vx/README.md).

| Kernel (pass) | Hand-written PTX, µs | Vx, µs | Vx / PTX | Main runs |
|---|---|---|---|---|
| `fp8_moe_vxmm16_down_at` vs the 408-instruction `fp8_moe_mma16_down_at` (decode) | 9.32 | 7.20 | **0.772** | Vx, `--moe-mma vx16` |
| `index_scores_chunk_at` (prefill, 8k; 0.957 at 30k) | 370.7 | 319.3 | **0.862** | Vx |
| `fp8_gemm_grouped_loop_m64`: barrier, TMA and bf16 helpers (batched decode) | 56.20 | 54.52 | **0.970** | Vx, `mbarrier.init` PTX |
| `fp8_gemm_grouped_m64`: the same helpers and wgmma (prefill) | 157.13 | 157.10 | **1.000** | Vx, `mbarrier.init` PTX |
| `index_q_bf16_at` (prefill) | 10.73 | 10.73 | **1.000** | Vx |
| `index_scores_mma_hist_at` warp body (decode, 30k) | 9.54 | 9.55 | **1.002** | Vx, `%laneid` PTX |
| the MoE routing helper in `fp8_moe_vxmm16_down_at` (decode) | 7.20 | 7.25 | 1.007 | PTX |
| `%laneid` in `index_scores_mma_hist_at` (decode, 30k; 1.000 at 8k) | 9.55 | 9.73 | 1.019 | PTX |
| `index_scores_mma_hist_rows_at` warp body (MTP verify) | 7.36 | 7.58 | 1.030 | PTX |
| `index_scores_mma_hist_slots_at` warp body (batched decode) | 28.51 | 29.57 | 1.037 | PTX |
| `mbarrier.init` in the MoE GEMMs (batched; prefill 1.002) | 54.52 | 57.56 | 1.056 | PTX |

How to read the table:
- Each value is the median µs a launch.
- In the first six rows, "PTX" is the all-PTX build and "Vx" is main.
- In the last five rows, "PTX" is main and "Vx" is the all-Vx build.

Notes on single rows:
- `index_scores_chunk_at` was converted on 20 Nov without a GPU run, so its 14% gain is new.
- The batched GEMM is the noisiest kernel here: its two runs differ by 2%, but they rank the builds the same.
- The MoE down kernel alone, with L2 flushed (`moe_down_bench.py`), is 0.867–0.883 of the PTX kernel's time.

**Libraries.**
- The batch-1 decode step launches only kernels written in Vx.
- Prefill and the batched decode path call cuBLASLt for their linear layers.

**Kernels that are not on the served path.** Nine kernel files with inline PTX are reachable only through options of
the Python engine, and four more are hardware probes (listed in §10). They can be retired at no speed cost.

## 7. The abstract against today's facts

| Claim in the abstract | Status |
|---|---|
| "at or ahead of SGLang's batch-1 decode speed" | **True**: 7–12% less time per output token |
| "every kernel written in Vx" | Mostly: all 76 kernels the server launches are Vx source files (§10), but prefill and batched decode also call cuBLASLt for linear layers |
| "zero lines of hand-written PTX" | **Not yet**: 8 of the 76 served kernels have inline PTX at `f4e9b6d`, where the numbers ran. On main now, with `--moe-mma vx16`, 5 places are left, and only 2 small ones in the batch-1 decode step (§6) |
| "put the Vx source of a hot kernel next to the PTX the compiler emits" | Ready: §5.1 |
| "including what didn't work" | Ready: §8 |

A wording that is true today:

> Fast LLM serving on NVIDIA GPUs usually depends on kernels full of hand-written PTX and inline assembly. Vx is a
> systems programming language where memory spaces and device topology are part of the type system. Its MLIR-based
> compiler generates the PTX that kernel experts normally write by hand. In this demo, I'll show glm-vx serving
> GLM-5.3 on 8×H200 with its kernels written in Vx, decoding 7–12% faster than SGLang at batch 1. We handed 99 pieces
> of hand-written PTX back to the compiler, and each kernel we swapped runs as fast or faster, with up to 23% less time. The
> few pieces left are places where the compiler's code measured slower, and I'll show why. I'll put the Vx source of a hot kernel next to the hand-written PTX it replaced and the PTX the
> compiler emits, and share what it took to get there, including what didn't work.

Possible titles:
- "Handing the PTX Back to the Compiler: Serving GLM Faster than SGLang at Batch 1 with Vx"
- "Almost Zero Hand-Written PTX: Serving GLM at SGLang Speed on H200 with Vx"

## 8. What didn't work (material for the last part of the talk)

- **Same instructions, another order, slower.**
  - `index_scores_mma_at` as NVVM ops gave the same 472 SASS instructions and 132 registers as the asm.
  - Only 70% of the order was the same, and it ran 1.04× slower on an H200 (geometric mean over 6 context
    lengths).
  - Lesson: counting instructions and registers is not enough. Time it.
- **Pure ops get moved.** As an op, the `%laneid` read is pure, so LLVM hoists it out of the loop. It then holds
  registers for the whole loop: +2 registers.
- **Hoisted addresses.** With `nvvm.mbarrier.init`, LLVM computes the 8 barrier addresses once and keeps them live:
  +3 registers in the H100/H200 GEMMs.
- **A split load lost its cache hint.** LLVM split a 16-byte `ld.global.nc.v4` into scalar loads, which dropped the
  `.nc` hint. A `freeze` keeps the load whole. The PTX pin tests caught it.
- **Warp primitives Vx can't write yet.** Without ballot and `bfind` in Vx, five timed attempts at the MoE routing
  step in plain Vx were all slower, by 0.4% to 27%. Two used shared memory, one used block barriers, one used
  registers per lane, and one used `lanes::argmax`.
- **MTP didn't pay off yet.** glm-vx's speculative decoding gives 100.5 tok/s/user, against 112.5 without it.
- **A batching server is slow at batch 1.** Single requests need the dedicated decode step: 48.7 against 112.5
  tok/s/user.

## 9. Files and sources

| What | Where |
|---|---|
| 2 Dec batch-1 run (InferenceX), summary log | [`data/2026-12-02-glm-vx-batch1-8xh200.log`](data/2026-12-02-glm-vx-batch1-8xh200.log) |
| 10 Dec batched run, GSM8K and MTP, summary log | [`data/2026-12-10-glm-vx-batched-8xh200.log`](data/2026-12-10-glm-vx-batched-8xh200.log) |
| MoE down: compiler PTX of the Vx kernel | [`kernels/moe-down/vx-matmul.compiler.ptx`](kernels/moe-down/vx-matmul.compiler.ptx) |
| MoE down: PTX of the hand-written kernel (its asm string inlined) | [`kernels/moe-down/hand-ptx.compiled.ptx`](kernels/moe-down/hand-ptx.compiled.ptx) |
| wgmma GEMM, PTX with the hand-written asm and with NVVM ops | [`kernels/wgmma/fp8_gemm_m64.hand-asm.ptx`](kernels/wgmma/fp8_gemm_m64.hand-asm.ptx), [`kernels/wgmma/fp8_gemm_m64.nvvm-ops.ptx`](kernels/wgmma/fp8_gemm_m64.nvvm-ops.ptx) |
| SGLang 0.5.22 batch-1 run | [`evidence/h200-20261118-z6`](https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/evidence/h200-20261118-z6/README.md) |
| glm-vx 19 Nov same-client run | [`evidence/h200-20261119-z27d`](https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/evidence/h200-20261119-z27d/README.md), [`evidence/h200-20261119-z35`](https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/evidence/h200-20261119-z35/README.md) |
| MoE down kernel benchmark | [`docs/benchmarks/2026-11-20-h200-moe-down`](https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/docs/benchmarks/2026-11-20-h200-moe-down/README.md) |
| Where glm-vx's batch-1 lead comes from (per-kernel profile, November) | [`sglang-comparison.md`](sglang-comparison.md) |
| Blog post on moving PTX to MLIR ops | <https://vxlang.org/blog/handing-the-ptx-back-to-the-compiler.html> |
| This week's changes, on main after `f4e9b6d` | `78de6ba` wgmma ops, `dfc1d2f` `--moe-mma vx16`, `6522a05` lane-id op, `b19985a` hist ops, `ee11438` batched gate/up groups |

Every kernel source file is linked in §10.

## 10. Kernel index

All 76 kernels `glm-vx-serve` launches, each listed under the first path that uses it (prefill, then the batch-1 decode step, then batched decode and MTP). Links point to main at `f4e9b6d`, the build that produced the 10 Dec numbers. Every kernel is a Vx source file; the "inline PTX" columns show the hand-written PTX inside it. The list comes from the launch trace of a recorded prefill and decode step (`host/decode/record_launches.py`, a 4-layer GLM-5.3 slice at rank 3 of 8) plus the kernels that `enable_batch` and `mtp.vx` load.

**Prefill** (27 kernels)

| Kernel source | Inline PTX at `f4e9b6d` (measured) | Inline PTX on main now |
|---|---|---|
| [`bf16_rows.vx`][bf16_rows.vx] | none | none |
| [`fp8_gemm_grouped_m64.vx`][fp8_gemm_grouped_m64.vx] | wgmma asm (6 blocks, via [`wgmma_m64n128k32.vx`][wgmma_m64n128k32.vx]) + `mbarrier.init` (1 line, via [`sm90.vx`][sm90.vx]) | `mbarrier.init` (1 line) |
| [`fp8_gemm_grouped_plan.vx`][fp8_gemm_grouped_plan.vx] | none | none |
| [`fp8_quant_rows.vx`][fp8_quant_rows.vx] | none | none |
| `glm_vx_gpu_add` in [`kernels.vx`][kernels.vx] | none | none |
| `glm_vx_gpu_copy` in [`kernels.vx`][kernels.vx] | none | none |
| `glm_vx_gpu_fp8_quant_groups` in [`fp8_quant.vx`][fp8_quant.vx] | none | none |
| `glm_vx_gpu_residual_rmsnorm` in [`kernels.vx`][kernels.vx] | none | none |
| `glm_vx_gpu_rmsnorm_rows` in [`kernels.vx`][kernels.vx] | none | none |
| `glm_vx_gpu_scale` in [`kernels.vx`][kernels.vx] | none | none |
| `glm_vx_gpu_swiglu` in [`kernels.vx`][kernels.vx] | none | none |
| [`index_key_rows.vx`][index_key_rows.vx] | none | none |
| [`index_q_bf16_at.vx`][index_q_bf16_at.vx] | none | none |
| [`index_scores_chunk_at.vx`][index_scores_chunk_at.vx] | `%laneid` (1 line) | none |
| [`iq_rows_prefill.vx`][iq_rows_prefill.vx] | none | none |
| [`kv_rows_prefill_bf16.vx`][kv_rows_prefill_bf16.vx] | none | none |
| [`mha_prefill_tc.vx`][mha_prefill_tc.vx] | none | none |
| [`mla_prefill_sparse_tc.vx`][mla_prefill_sparse_tc.vx] | none | none |
| [`moe_combine_rows_bf16.vx`][moe_combine_rows_bf16.vx] | none | none |
| [`moe_group_count.vx`][moe_group_count.vx] | none | none |
| [`moe_group_finish.vx`][moe_group_finish.vx] | none | none |
| [`moe_group_offsets.vx`][moe_group_offsets.vx] | none | none |
| [`moe_group_place.vx`][moe_group_place.vx] | none | none |
| [`q_rows_prefill.vx`][q_rows_prefill.vx] | none | none |
| [`router_topk_rows.vx`][router_topk_rows.vx] | none | none |
| [`rows_bf16_f32.vx`][rows_bf16_f32.vx] | none | none |
| [`topk_select_rows.vx`][topk_select_rows.vx] | none | none |

**Batch-1 decode step** (24 kernels)

| Kernel source | Inline PTX at `f4e9b6d` (measured) | Inline PTX on main now |
|---|---|---|
| [`argmax_pair.vx`][argmax_pair.vx] | none | none |
| [`bf16_matvec4.vx`][bf16_matvec4.vx] | none | none |
| [`decode_inputs.vx`][decode_inputs.vx] | none | none |
| [`decode_next.vx`][decode_next.vx] | none | none |
| [`fp8_matvec_cols_cvt.vx`][fp8_matvec_cols_cvt.vx] | none | none |
| [`fp8_matvec_cvt_tiles.vx`][fp8_matvec_cvt_tiles.vx] | none | none |
| [`fp8_matvec_cvt_tiles3.vx`][fp8_matvec_cvt_tiles3.vx] | none | none |
| [`fp8_matvec_heads_cvt.vx`][fp8_matvec_heads_cvt.vx] | none | none |
| [`fp8_moe_cvt_gate_up.vx`][fp8_moe_cvt_gate_up.vx] | none | none |
| `glm_vx_gpu_index_key_at` in [`kernels.vx`][kernels.vx] | none | none |
| `glm_vx_gpu_residual_rmsnorm8` in [`kernels.vx`][kernels.vx] | none | none |
| `glm_vx_gpu_rmsnorm` in [`kernels.vx`][kernels.vx] | none | none |
| `glm_vx_gpu_rmsnorm_pair` in [`kernels.vx`][kernels.vx] | none | none |
| `glm_vx_gpu_rope_strided` in [`kernels.vx`][kernels.vx] | none | none |
| [`index_scores_mma_hist_at.vx`][index_scores_mma_hist_at.vx] | whole warp body | `%laneid` (1 line) |
| [`kv_rows_bf16_at.vx`][kv_rows_bf16_at.vx] | none | none |
| [`mla_flash_merge_at.vx`][mla_flash_merge_at.vx] | none | none |
| [`mla_q_rope_bf16_at.vx`][mla_q_rope_bf16_at.vx] | none | none |
| [`mla_tc_at.vx`][mla_tc_at.vx] | none | none |
| [`fp8_moe_mma16_down_at.vx`][fp8_moe_mma16_down_at.vx] (default) | whole warp body + routing helper | whole warp body + routing helper |
| [`fp8_moe_vxmm16_down_at.vx`][fp8_moe_vxmm16_down_at.vx] (with `--moe-mma vx16`) | routing helper (~45 instructions) | routing helper (~45 instructions) |
| [`router_bf16.vx`][router_bf16.vx] | none | none |
| [`topk_select_bitmap_at.vx`][topk_select_bitmap_at.vx] | none | none |
| [`tp_all_reduce.vx`][tp_all_reduce.vx] | none | none |

**Batched decode and MTP (in addition to the prefill and decode kernels they reuse)** (25 kernels)

| Kernel source | Inline PTX at `f4e9b6d` (measured) | Inline PTX on main now |
|---|---|---|
| [`argmax_pair_rows.vx`][argmax_pair_rows.vx] | none | none |
| [`argmax_rows.vx`][argmax_rows.vx] | none | none |
| [`bf16_matvec4_rows.vx`][bf16_matvec4_rows.vx] | none | none |
| [`concat_rows.vx`][concat_rows.vx] | none | none |
| [`fp8_gemm_grouped_loop_m64.vx`][fp8_gemm_grouped_loop_m64.vx] | wgmma asm (6 blocks, via [`wgmma_m64n128k32.vx`][wgmma_m64n128k32.vx]) + `mbarrier.init` (1 line, via [`sm90.vx`][sm90.vx]) | `mbarrier.init` (1 line) |
| [`fp8_matvec_cols_cvt_rows.vx`][fp8_matvec_cols_cvt_rows.vx] | none | none |
| [`fp8_matvec_cvt_tiles3_m4.vx`][fp8_matvec_cvt_tiles3_m4.vx] | none | none |
| [`fp8_matvec_cvt_tiles_m4.vx`][fp8_matvec_cvt_tiles_m4.vx] | none | none |
| [`fp8_matvec_heads_cvt_rows.vx`][fp8_matvec_heads_cvt_rows.vx] | none | none |
| [`fp8_moe_cvt_gate_up_rows.vx`][fp8_moe_cvt_gate_up_rows.vx] | none | none |
| [`index_key_rows_at.vx`][index_key_rows_at.vx] | none | none |
| [`index_key_slots_at.vx`][index_key_slots_at.vx] | none | none |
| [`index_scores_mma_hist_rows_at.vx`][index_scores_mma_hist_rows_at.vx] | whole warp body | whole warp body |
| [`index_scores_mma_hist_slots_at.vx`][index_scores_mma_hist_slots_at.vx] | whole warp body | whole warp body |
| [`kv_cache_rows_at.vx`][kv_cache_rows_at.vx] | none | none |
| [`kv_cache_slots_at.vx`][kv_cache_slots_at.vx] | none | none |
| [`mla_flash_merge_rows_at.vx`][mla_flash_merge_rows_at.vx] | none | none |
| [`mla_q_rope_bf16_rows_at.vx`][mla_q_rope_bf16_rows_at.vx] | none | none |
| [`mla_tc_rows_at.vx`][mla_tc_rows_at.vx] | none | none |
| [`mla_tc_slots_at.vx`][mla_tc_slots_at.vx] | none | none |
| [`moe_combine_cols_bf16.vx`][moe_combine_cols_bf16.vx] | none | none |
| [`moe_tile_plan.vx`][moe_tile_plan.vx] | none | none |
| [`rows_inputs.vx`][rows_inputs.vx] | none | none |
| [`token_next.vx`][token_next.vx] | none | none |
| [`topk_select_bitmap_rows_at.vx`][topk_select_bitmap_rows_at.vx] | none | none |

**Kernels with inline PTX that `glm-vx-serve` does not run** (only the Python engine's options reach them):

[`index_scores_chunk_hist_at.vx`][index_scores_chunk_hist_at.vx], [`index_scores_fp8_at.vx`][index_scores_fp8_at.vx], [`index_scores_fp8_hist_at.vx`][index_scores_fp8_hist_at.vx], [`index_scores_mma16_at.vx`][index_scores_mma16_at.vx], [`index_scores_mma16_hist_at.vx`][index_scores_mma16_hist_at.vx], [`index_scores_mma_at.vx`][index_scores_mma_at.vx], [`fp8_moe_mma16_gate_up_at.vx`][fp8_moe_mma16_gate_up_at.vx], [`fp8_moe_mma16p_gate_up_at.vx`][fp8_moe_mma16p_gate_up_at.vx], [`fp8_moe_mma_down_at.vx`][fp8_moe_mma_down_at.vx].

**Probes** (hardware tests of single instructions, not used for serving): [`mma_bf16_sm80.vx`][mma_bf16_sm80.vx], [`wgmma_bf16_sm90a.vx`][wgmma_bf16_sm90a.vx], [`wgmma_fp8_fn_sm90a.vx`][wgmma_fp8_fn_sm90a.vx], [`wgmma_fp8_sm90a.vx`][wgmma_fp8_sm90a.vx].

**Other files in the comparisons:** [`topk_mb_write_at.vx`][topk_mb_write_at.vx], [`topk_mb_list_at.vx`][topk_mb_list_at.vx], [`gen_topk_hist.py`][gen_topk_hist.py], [`topk_common.vx`][topk_common.vx], [`fp8_gemm_m64.vx`][fp8_gemm_m64.vx], [`gen_fp8_gemm.py`][gen_fp8_gemm.py], [`gen_moe_mma.py`][gen_moe_mma.py].

[argmax_pair.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/argmax_pair.vx
[argmax_pair_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/argmax_pair_rows.vx
[argmax_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/argmax_rows.vx
[bf16_matvec4.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/bf16_matvec4.vx
[bf16_matvec4_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/bf16_matvec4_rows.vx
[bf16_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/bf16_rows.vx
[concat_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/concat_rows.vx
[decode_inputs.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/decode_inputs.vx
[decode_next.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/decode_next.vx
[fp8_gemm_grouped_loop_m64.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_gemm/fp8_gemm_grouped_loop_m64.vx
[fp8_gemm_grouped_m64.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_gemm/fp8_gemm_grouped_m64.vx
[fp8_gemm_grouped_plan.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_gemm/fp8_gemm_grouped_plan.vx
[fp8_gemm_m64.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_gemm/fp8_gemm_m64.vx
[fp8_matvec_cols_cvt.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_matvec_cols_cvt.vx
[fp8_matvec_cols_cvt_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_matvec_cols_cvt_rows.vx
[fp8_matvec_cvt_tiles.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_matvec_cvt_tiles.vx
[fp8_matvec_cvt_tiles3.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_matvec_cvt_tiles3.vx
[fp8_matvec_cvt_tiles3_m4.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_matvec_cvt_tiles3_m4.vx
[fp8_matvec_cvt_tiles_m4.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_matvec_cvt_tiles_m4.vx
[fp8_matvec_heads_cvt.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_matvec_heads_cvt.vx
[fp8_matvec_heads_cvt_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_matvec_heads_cvt_rows.vx
[fp8_moe_cvt_gate_up.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_moe_cvt_gate_up.vx
[fp8_moe_cvt_gate_up_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_moe_cvt_gate_up_rows.vx
[fp8_moe_mma16_down_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_mma/fp8_moe_mma16_down_at.vx
[fp8_moe_mma16_gate_up_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_mma/fp8_moe_mma16_gate_up_at.vx
[fp8_moe_mma16p_gate_up_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_mma/fp8_moe_mma16p_gate_up_at.vx
[fp8_moe_mma_down_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_mma/fp8_moe_mma_down_at.vx
[fp8_moe_vxmm16_down_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_mma/fp8_moe_vxmm16_down_at.vx
[fp8_quant.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/fp8_quant.vx
[fp8_quant_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_quant_rows.vx
[gen_fp8_gemm.py]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_gemm/gen_fp8_gemm.py
[gen_moe_mma.py]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_mma/gen_moe_mma.py
[index_key_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_key_rows.vx
[index_key_rows_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_key_rows_at.vx
[index_key_slots_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_key_slots_at.vx
[index_q_bf16_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/index_q_bf16_at.vx
[index_scores_chunk_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/index_scores_chunk_at.vx
[index_scores_chunk_hist_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/index_scores_chunk_hist_at.vx
[index_scores_fp8_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/index_scores_fp8_at.vx
[index_scores_fp8_hist_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/index_scores_fp8_hist_at.vx
[index_scores_mma16_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/index_scores_mma16_at.vx
[index_scores_mma16_hist_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/index_scores_mma16_hist_at.vx
[index_scores_mma_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/index_scores_mma_at.vx
[index_scores_mma_hist_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/index_scores_mma_hist_at.vx
[index_scores_mma_hist_rows_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/index_scores_mma_hist_rows_at.vx
[index_scores_mma_hist_slots_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/index_scores_mma_hist_slots_at.vx
[iq_rows_prefill.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/iq_rows_prefill.vx
[kernels.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/kernels.vx
[kv_cache_rows_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/kv_cache_rows_at.vx
[kv_cache_slots_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/kv_cache_slots_at.vx
[kv_rows_bf16_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/kv_rows_bf16_at.vx
[kv_rows_prefill_bf16.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/kv_rows_prefill_bf16.vx
[mha_prefill_tc.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/mha_prefill_tc.vx
[mla_flash_merge_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/mla_flash_merge_at.vx
[mla_flash_merge_rows_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/mla_flash_merge_rows_at.vx
[mla_prefill_sparse_tc.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/mla_prefill_sparse_tc.vx
[mla_q_rope_bf16_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/mla_q_rope_bf16_at.vx
[mla_q_rope_bf16_rows_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/mla_q_rope_bf16_rows_at.vx
[mla_tc_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/mla_tc_at.vx
[mla_tc_rows_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/mla_tc_rows_at.vx
[mla_tc_slots_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/mla_tc_slots_at.vx
[mma_bf16_sm80.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/probes/mma_bf16_sm80.vx
[moe_combine_cols_bf16.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_combine_cols_bf16.vx
[moe_combine_rows_bf16.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_combine_rows_bf16.vx
[moe_group_count.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_group_count.vx
[moe_group_finish.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_group_finish.vx
[moe_group_offsets.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_group_offsets.vx
[moe_group_place.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_group_place.vx
[moe_tile_plan.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/moe_tile_plan.vx
[q_rows_prefill.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/q_rows_prefill.vx
[router_bf16.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/router_bf16.vx
[router_topk_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/router_topk_rows.vx
[rows_bf16_f32.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/rows_bf16_f32.vx
[rows_inputs.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/rows_inputs.vx
[sm90.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_gemm/sm90.vx
[token_next.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/token_next.vx
[topk_common.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/topk_common.vx
[topk_select_bitmap_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/topk_select_bitmap_at.vx
[topk_select_bitmap_rows_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/topk_select_bitmap_rows_at.vx
[topk_select_rows.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/topk_select_rows.vx
[tp_all_reduce.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/tp_all_reduce.vx
[wgmma_bf16_sm90a.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/probes/wgmma_bf16_sm90a.vx
[wgmma_fp8_fn_sm90a.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/probes/wgmma_fp8_fn_sm90a.vx
[wgmma_fp8_sm90a.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/probes/wgmma_fp8_sm90a.vx
[wgmma_m64n128k32.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/fp8_gemm/wgmma_m64n128k32.vx
[topk_mb_write_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/topk_mb_write_at.vx
[topk_mb_list_at.vx]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/topk_mb_list_at.vx
[gen_topk_hist.py]: https://github.com/vx-lang/glm-vx/blob/f4e9b6d632646e7c8002bcb7a926cf478e21de25/gpu/spawn/index_mma/gen_topk_hist.py
