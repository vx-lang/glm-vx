# Live demo: 1 minute of slides, 3–4 minutes of demo

The plan: show slide 1, then, in a terminal, the MoE down projection two ways: with a hand-written PTX core and in
plain Vx. Show their source, what `ptxas` makes of them, the wgmma result, and last both kernels timed live on one
H200. Steps 1–3 run on the laptop in under a second a command and need no GPU. Step 4 needs a 1×H200 box over ssh,
and has a recorded video as its fallback. No 8×H200 on stage. Keep every claim to what `README.md` lists.

## Running order (5 minutes)

| Time | What | Where |
|---|---|---|
| 0:00–1:00 | Slide 1: the batch-1 numbers | `slides.pdf` |
| 1:00–1:40 | Step 1: the two kernels' source | editor |
| 1:40–2:30 | Step 2: `ptxas`, registers and spills | laptop terminal |
| 2:30–3:00 | Step 3: wgmma, byte-identical machine code | laptop terminal |
| 3:00–4:00 | Step 4: both kernels timed live on one H200 | ssh to the H200 box |
| 4:00–5:00 | Slack, or slide 2 as the summary | |

Slide 2 is what steps 1–4 show live, so it is a backup: show it if the terminal fails, or for ten seconds at the end.
Slide 3 (every PTX → Vx swap, measured) is for questions.
If time is short, cut step 3, not step 4.

## Before the talk

- **The repo on main.** The kernel files and `kernels/` below are main's; an older branch has different versions of
  both `.vx` files.
- **The tools.** Set these once in the laptop terminal. The numbers below are from ptxas 13.1; another ptxas that
  knows sm_90a should give the same picture, but check the numbers before the talk.
  ```bash
  cd ~/go/glm-vx
  PTXAS=/usr/local/cuda-13.1/bin/ptxas
  NVDISASM=/mnt/scratch/nvhpc/sdk/Linux_x86_64/26.9/cuda/13.3/bin/nvdisasm
  K=nvidia-social/kernels
  ```
- **The H200 box.** One H200, about $2.50 an hour. It needs no model weights, so it is ready in minutes: an NVIDIA
  driver, Python 3 with numpy, the repo at main, and the built kernels in `gpu/build/spawn` (`copy.ptx` for the L2
  flush and `moe_mma/`). The rehearsal on 11 Dec took 2 minutes from create to ssh on Nebius (eu-north1, $2.41 an
  hour, Ubuntu 24.04 with CUDA 13.0), then 26 seconds for a venv with numpy. Build the kernels on the laptop and copy
  the folder over:
  ```bash
  PTXAS=/usr/local/cuda-13.1/bin/ptxas gpu/spawn/moe_mma/build.sh
  python3 gpu/spawn/build.py --source gpu/spawn/copy.vx --output gpu/build/spawn/copy.ptx
  ```
  The plain-Vx kernel's PTX that this builds is byte for byte `kernels/moe-down/vx-matmul.compiler.ptx`, the file
  step 2 shows, so step 4 times the code on screen.
- **Rehearse step 4 on the box** once before the talk; the first run also JIT-compiles the PTX for the GPU.
- **The fallback is a video** in `video/`, recorded on 11 Dec on a real H200 (the commands typed out, the output and
  its timing as they ran):
  - `video/step4-h200.mp4` (22 s): step 4 alone;
  - `video/demo-steps-2-4.mp4` (53 s): steps 2, 3 and 4 in one terminal.

  If the box is gone on stage, play `step4-h200.mp4` and say it was recorded the day before. Without a video player,
  `python3 nvidia-social/moe_down_live.py --json docs/benchmarks/2026-11-20-h200-moe-down/logs/inline-slot-1.json`
  prints the 20 Nov run's table on the laptop.
- **A laptop without CUDA tools** (a Mac has no `ptxas`): run steps 2–3 on the box too. Its image has `ptxas` and
  `nvdisasm` in `/usr/local/cuda/bin`, but it is CUDA 13.0, not 13.1, so check its numbers in the rehearsal.
- **Three panes**, so nothing long is typed live: an editor with the two `.vx` files side by side, a laptop terminal
  with the `ptxas` commands ready, and an ssh terminal on the H200 box in the repo.

## Slide 1 (0:00–1:00)

Say three things:
- One request at a time, 8×H200, TP8, block FP8, the same as SGLang 0.5.22 without MTP.
- 8.06 ms per token against SGLang's 9.18, and the same GSM8K score with the same script.
- Every one of the 76 kernels the server runs is a Vx source file, the all-reduce between the GPUs too. In the build
  that was measured, 8 of them still had some hand-written PTX inside. Then: "Let me show you the biggest one, and
  what happened when we took the PTX out."

## Step 1: the two sources (1:00–1:40)

Open them side by side:
- `gpu/spawn/moe_mma/fp8_moe_mma16_down_at.vx`, **line 45**, with word wrap on: the warp body is one
  `llvm.inline_asm` string, 11.6 KB on one line, 408 hand-written PTX instructions. Scroll it once; that is the
  point.
- `gpu/spawn/moe_mma/fp8_moe_vxmm16_down_at.vx`, **lines 52–99**: the same warp body in 48 lines of Vx. The
  tensor-core work is line 96:
  ```rust
  acc[w] = (down[tile[w]] as f32) @ (xs[w] as f32);
  ```

Say: "Same job, the MoE down projection for one token. Both are Vx kernels. On the left, the warp's work is PTX an
expert wrote. On the right, it is a matmul between a tile of FP8 weights in HBM and the activations in shared memory,
and the compiler writes the PTX."

## Step 2: ptxas, registers and spills (1:40–2:30)

`nvidia-social/moe_down_ptxas.sh` runs these commands and prints each before it runs it (`set -x`), with ptxas's full `-v`
output and the HMMA count as `+ grep -c HMMA` over `++ nvdisasm -c /tmp/hand.cubin` (bash traces the disassembly
second). It finds `ptxas` and `nvdisasm` on PATH or in `/usr/local/cuda/bin`, or takes exported `PTXAS` and
`NVDISASM`. The commands by hand:

```bash
$PTXAS -arch=sm_90a -v $K/moe-down/hand-ptx.compiled.ptx -o /tmp/hand.cubin 2>&1 | grep -E 'registers|spill'
$PTXAS -arch=sm_90a -v $K/moe-down/vx-matmul.compiler.ptx -o /tmp/vx.cubin 2>&1 | grep -E 'registers|spill'
$NVDISASM -c /tmp/hand.cubin | grep -c HMMA
$NVDISASM -c /tmp/vx.cubin | grep -c HMMA
```

What it prints (ptxas 13.1):
```
    120 bytes stack frame, 136 bytes spill stores, 124 bytes spill loads
ptxas info    : Used 72 registers, used 1 barriers, 120 bytes cumulative stack size, 576 bytes smem
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 52 registers, used 1 barriers, 42176 bytes smem
16
16
```

Say:
- "Both do the same 16 tensor-core instructions."
- "The PTX one is capped at 72 registers and spills to the stack. The plain-Vx one uses 52 and doesn't spill: it
  converts the activations once a block, in shared memory, where the PTX one did it in every lane."
- "Fewer registers isn't speed by itself. In a minute we'll time them."

## Step 3: Hopper's wgmma, without the asm (2:30–3:00)

```bash
$PTXAS -arch=sm_90a -v $K/wgmma/fp8_gemm_m64.hand-asm.ptx -o /tmp/w_hand.cubin 2>&1 | grep registers
$PTXAS -arch=sm_90a -v $K/wgmma/fp8_gemm_m64.nvvm-ops.ptx -o /tmp/w_ops.cubin 2>&1 | grep registers
diff <($NVDISASM /tmp/w_hand.cubin) <($NVDISASM /tmp/w_ops.cubin) && echo "BYTE-IDENTICAL SASS"
```

It prints `Used 227 registers` twice, then `BYTE-IDENTICAL SASS`.

`nvidia-social/wgmma_identical.sh` does the same with `set -x`, and checks more: 4 wgmma instructions (`QGMMA`) in each, then
`cmp` of the two whole cubins, which ends with `BYTE-IDENTICAL: the two cubins are the same bytes`. Checked with
ptxas 13.1 on the laptop and 13.0 on the H200 box on 11 Dec.

Say: "The FP8 GEMM's wgmma was six asm blocks with 131 operand constraints. Now it is typed MLIR NVVM ops, and the
machine code is byte for byte the same." Then say it straight: this one matches the expert, it doesn't beat them, and
MLIR still prints `wgmma.mma_async` as inline asm text in the PTX. The compiler writes that text, not a person.

## Step 4: both kernels on one H200, live (3:00–4:00)

On the H200 box, in the repo:
```bash
python3 nvidia-social/moe_down_live.py
```

It runs `docs/benchmarks/2026-11-20-h200-moe-down/moe_down_bench.py`: both kernels on the same random inputs, each
timed with CUDA events, the L2 cache flushed before every launch, three rounds of 50 launches. It takes about 5
seconds, so say this before pressing Enter: "This is one decode step's MoE down projection on one of the eight GPUs:
9 experts, a 6144 by 256 FP8 weight block each. The cache is flushed before every launch, so the weights come from HBM
as they do in a real step."

What it printed in the 11 Dec rehearsal, the run in `video/step4-h200.mp4`:
```
MoE down projection, one decode step on one TP8 rank: 6144 rows x 256, 9 experts, FP8 weights
GPU time on one H200, L2 flushed before each launch; median of 3 rounds [fastest-slowest]

  inline-PTX core  fp8_moe_mma16_down_at    13.60 us  [13.58-13.63]
  plain Vx         fp8_moe_vxmm16_down_at   11.74 us  [11.74-11.78]

  plain Vx / inline PTX = 0.864  (13.6% less time)
  outputs: all finite; the two kernels differ by 6.9e-08 of max |out|; each within 1.9e-07 of the f16 reference
```

Five runs that day: the PTX kernel 13.54–13.76 µs, the plain-Vx one 11.74–12.18 µs, 11.4% to 13.6% less time.
So expect "about 12%" live, give or take 1.5 points.

Say:
- Read the two times and the ratio: "About 12% less time, from taking the PTX out, and the outputs agree."
- "In a whole decode step on one H200 that is 3.4% faster. The published 8.06 ms used the PTX kernel; the Vx one
  becomes the default after an 8-GPU accuracy run."

Don't quote a bandwidth. 14 MB in 12 µs is about 1.2 TB/s, a quarter of the H200's peak: a kernel this small is
bound by latency, not bandwidth.

## If asked

- **Does the 8.06 ms server run the plain-Vx kernel?** Not yet. Both MoE down kernels are Vx files; the published
  numbers use the one whose warp body is the 408-instruction PTX string. The plain-Vx one is on main behind
  `--moe-mma vx16`: 3.4% faster on a 12-layer decode step on one H200, not yet measured end to end on 8 GPUs.
- **Is it zero PTX?** No. On main, 18 places in 14 kernel files still have inline PTX. With `--moe-mma vx16`, the
  batch-1 decode step has 2 small ones: a routing helper of about 45 instructions (Vx has no ballot or `bfind` yet;
  five plain-Vx versions ran 0.4–27% slower) and one `%laneid` line (report.md §6).
- **Is every Vx kernel as fast as the PTX it replaced?** Wherever the server runs the Vx version, yes: slide 3, every swap timed in one H200 run (MoE down 0.772×, prefill indexer 0.862×, the rest 0.970–1.002×). The 4 PTX pieces left each measured 0.7–5.6% slower as Vx, and that is why they stay (report.md §6).
- **"Hand-written"?** `gen_moe_mma.py` writes the string out, unrolling PTX that a person wrote: a person chose
  every one of the 408 instructions, and LLVM can't see inside the string.
- **Is it all Vx between the GPUs?** The all-reduces are a Vx kernel, `tp_all_reduce.vx`, a one-shot sum over
  NVLink. NCCL does one small thing a step: it gathers each GPU's best next token. So not "no NCCL".
- **Time to first token, many users at once, MTP?** Behind SGLang, or not measured like for like. Not claimed
  (report.md §2 and §4).
- **How do you keep LLVM from undoing this?** `gpu/spawn/ptx_pins.py` and `test_ptx_pins.py` pin the instruction
  forms, registers and spills of 20 kernels (the FP8 GEMMs and the indexer, not the MoE down kernels). They caught a
  16-byte load that LLVM split and that lost its `.nc` hint.
- **How do you debug kernels without a GPU?** The same Vx kernels run on a CPU, one thread a lane
  (`docs/blog/2026-11-16-testing-gpu-kernels-on-a-cpu.md`).

## What changed from the first draft

- The live GPU part is the microbenchmark on one H200, not GLM-5.3 streaming on 8×H200: an 8×H200 box costs about
  $12 an hour and takes about 45 minutes to get ready (the weights alone took 35 minutes to download), and a spot box
  can be taken back mid-talk. One H200 needs no weights and costs about $2.50 an hour. `stream.py` stays, for a
  recording of the stream if you want one.
- Rehearsed on a real H200 on 11 Dec: five runs, recorded as the fallback videos in `video/`.
- Cut to fit 1 + 3–4 minutes: the PTX-pin and CPU demos are Q&A answers.
- "412 instructions" was 412 statements: 4 of them are `.reg` declarations, so 408 instructions.
- No "no CUDA C" or "no NCCL" claim, and no SGLang race.
- `moe_down_live.py` prints the benchmark as the table above; `stream.py` prints a stream's ms/token.
- The kernel line numbers are main's (line 45, lines 52–99), and `ptxas`/`nvdisasm` have their full paths.
