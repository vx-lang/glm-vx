# Talk material: "Zero Hand-Written PTX: Serving GLM at SGLang Speed on H200 with Vx"

Everything for the talk is in this folder (prepared 2026-12-10). Start with [`report.md`](report.md). It has the
numbers, the three kernel comparisons, what is left as PTX, a wording of the abstract that is true today, and what
didn't work.

## The claims in one screen

| Claim | Evidence |
|---|---|
| Batch-1 decode **7–12% faster per token than SGLang 0.5.22**: 8.06 vs 9.18 ms at 1k/1k; 8.55 vs 9.18 and 8.34 vs 9.00 ms with SGLang's own client | report.md §1 |
| Same hardware and parallelism: 8×H200, TP8, GLM-5.3 block FP8 | report.md §1 |
| Same accuracy: GSM8K 0.915–0.920 for glm-vx, 0.915 for SGLang with the same script | report.md §3 |
| A hot kernel, the MoE down projection: 48 lines of Vx, whose tensor-core work is one `@` line, beat 408 hand-written PTX instructions (11.90 vs 13.61 µs, no spills, −3.4% decode step) | report.md §5.1 |
| The compiler sees through what asm hid: top-k vote, SASS 8 → 4 instructions (in the Python engine's top-k kernels, not the server's) | report.md §5.2 |
| Every kernel the server runs, 76 of them, is a Vx source file, all linked | report.md §10 |
| Hopper's wgmma from MLIR ops: byte-identical SASS in all three FP8 GEMMs | report.md §5.3 |
| Every kernel swapped from hand-written PTX to Vx runs as fast or faster, up to 23% less time (MoE down 0.772×, prefill indexer 0.862×); the 4 PTX pieces left each measured 0.7–5.6% slower as Vx | report.md §6, `docs/benchmarks/2026-12-11-h200-ptx-vs-vx` |

**Don't claim:**
- "zero" PTX. 8 of the 76 served kernels contain inline PTX at `f4e9b6d`, the build the numbers ran on. On main now,
  with `--moe-mma vx16`, the batch-1 decode step has only 2 small pieces left, a routing helper and one
  `%laneid` line (report.md §6);
- time to first token, which is behind SGLang;
- batched throughput, about 3× behind;
- MTP.

## Suggested slide outline

1. **Title**, with the wording from report.md §7.
2. **The problem.** Fast serving kernels are full of hand-written PTX. Show 2–3 lines of the 11.6 KB
   `down_mma_warp` asm string (report.md §5.1).
3. **Vx in one slide.** Memory spaces and devices are in the types, `spawn` puts work on blocks, subgroups and
   lanes, and `@` is a tile matmul.
4. **Result.** The batch-1 table, glm-vx against SGLang (report.md §1). Say it plainly: one request at a time,
   8×H200, TP8, FP8.
5. **The hot kernel, side by side.** Three panes: the Vx line, the hand-written PTX excerpt, and the compiler's PTX
   excerpt (report.md §5.1), plus the measurement table.
6. **Why the compiler won.** No spills (52 against 72 registers), and the activations converted once per block,
   where the hand-written kernel did it in every lane.
7. **The compiler sees through the asm.** The top-k vote example, SASS 8 → 4 instructions (report.md §5.2). Say
   that these are the Python engine's top-k kernels.
8. **Even wgmma.** 131-constraint asm against NVVM ops, with byte-identical SASS (report.md §5.3).
9. **What didn't work** (report.md §8):
   - same instructions in another order ran 4% slower;
   - LLVM hoisting `%laneid` and the barrier addresses cost registers;
   - a split load lost its cache hint;
   - warp primitives Vx can't write yet.
10. **What's left and what's next:**
    - the 5 PTX places;
    - prefill (time to first token) and batched throughput;
    - MTP;
    - ballot and `bfind` in Vx, so the routing helper can become plain Vx.

## Files

| File | What |
|---|---|
| `report.md` | The full report; §10 links every kernel source file on GitHub (main at `f4e9b6d`) |
| `demo-idea.md` | The live demo: 1 minute of slides and 3–4 minutes in a terminal, ending with both MoE down kernels timed on one H200 |
| `moe_down_ptxas.sh` | The demo's step 2 as a script that prints each command (`set -x`): `ptxas` registers and spills, and the HMMA count, of the two MoE down kernels |
| `wgmma_identical.sh` | The demo's step 3, the same way: the FP8 GEMM with hand-written wgmma asm and with NVVM ops, 4 QGMMA each and the two cubins the same bytes |
| `moe_down_live.py` | The demo's step 4: runs the MoE down microbenchmark on one H200 and prints both kernels' times in a few lines |
| `stream.py` | Streams one completion from glm-vx-serve and prints its ms/token (for a recording; not in the live demo) |
| `video/step4-h200.mp4` | Backup video (22 s), 11 Dec on a real H200: `moe_down_live.py` timing both MoE down kernels |
| `video/demo-steps-2-4.mp4` | Backup video (53 s): the demo's steps 2–4 in one terminal (`ptxas`, wgmma diff, the H200 timing) |
| `video/*.cast` | The same two recordings as asciinema files, to replay in a terminal or re-render |
| `sglang-comparison.md` | Why glm-vx is faster at batch 1: SGLang's and glm-vx's decode step, part by part, from November's kernel profiles |
| `data/2026-12-02-glm-vx-batch1-8xh200.log` | Summary log of the 2 Dec batch-1 run: InferenceX 1k/1k and 8k/1k, and token identity with the Python engine |
| `data/2026-12-10-glm-vx-batched-8xh200.log` | Summary log of the 10 Dec run: batched InferenceX 8k/1k at 1/4/8/16 concurrent requests, GSM8K, and MTP. Its "0 of 10 requests the same as the Python engine" line is expected: batched decode quantizes activations per batch, as SGLang does, so its low bits depend on the batch. GSM8K is the accuracy check for this run |
| `kernels/moe-down/vx-matmul.compiler.ptx` | The PTX vxc emits for `fp8_moe_vxmm16_down_at`, the plain-Vx matmul kernel |
| `kernels/moe-down/hand-ptx.compiled.ptx` | The PTX of `fp8_moe_mma16_down_at`, with its hand-written asm string inlined |
| `kernels/wgmma/fp8_gemm_m64.hand-asm.ptx` | The FP8 GEMM's PTX with hand-written wgmma asm (main) |
| `kernels/wgmma/fp8_gemm_m64.nvvm-ops.ptx` | The same GEMM with wgmma as NVVM ops (on main since `78de6ba`); its SASS is byte-identical |

To reproduce the register and SASS numbers, assemble the PTX for sm_90a with ptxas 13.1:
```
ptxas -arch=sm_90a -v kernels/moe-down/vx-matmul.compiler.ptx -o vx.cubin
ptxas -arch=sm_90a -v kernels/moe-down/hand-ptx.compiled.ptx -o hand.cubin
nvdisasm -c vx.cubin | grep -c HMMA
```

The Vx sources of every kernel are linked in report.md §10.
