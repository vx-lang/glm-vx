# Live demo: 1 minute of slides, 3–4 minutes of demo

The plan: show slide 1, stream GLM-5.3 from glm-vx on 8×H200 (live or recorded), then show live, in a terminal, why
the plain-Vx MoE down kernel beats the one with a hand-written PTX core. The kernel part runs on a laptop in under a
second a command and needs no GPU, so it is the part that can't fail. Keep every claim to what `README.md` lists.

## Running order (5 minutes)

| Time | What | Needs |
|---|---|---|
| 0:00–1:00 | Slide 1: the batch-1 numbers | `slides.pdf` |
| 1:00–2:00 | Act 1: one request streaming from glm-vx-serve, then its ms/token | an 8×H200 box running glm-vx-serve, or a recording |
| 2:00–4:30 | Act 2: the two kernels' source, `ptxas`, `nvdisasm` | a terminal in this repo on main, `ptxas` and `nvdisasm` |
| 4:30–5:00 | Slack, or slide 2 as the summary | |

Slide 2 is what Act 2 shows live, so it is a backup: show it only if the terminal fails, or for ten seconds at the end.

## Before the talk

- **The repo on main.** The kernel files and `kernels/` below are main's; an older branch has different versions of
  both `.vx` files.
- **The tools.** Set these once in the terminal you will use. The numbers below are from ptxas 13.1; another ptxas
  that knows sm_90a should give the same picture, but check the numbers before the talk.
  ```bash
  cd ~/go/glm-vx
  PTXAS=/usr/local/cuda-13.1/bin/ptxas
  NVDISASM=/mnt/scratch/nvhpc/sdk/Linux_x86_64/26.9/cuda/13.3/bin/nvdisasm
  K=nvidia-social/kernels
  ```
- **Three panes**, so nothing long is typed live: an editor with the two `.vx` files side by side (Act 2, step 1), a
  terminal with the `ptxas` commands ready (steps 2–3), and the Act 1 stream (a terminal on the GPU box, or the
  recording).
- **The GPU box for Act 1, if live.** An 8×H200 box costs about $12 an hour, and getting it ready takes about 45
  minutes: on 2 Dec the weights took 35 minutes to download and glm-vx-serve 3 minutes to start. Start it about an
  hour before the talk. A spot box can be taken back mid-talk, so record Act 1 on the same box first and keep the
  recording as the fallback. Run the server as the published numbers were run: batch 1, no `--batch`, no `--mtp` and
  no `--moe-mma vx16`. The vx16 kernel from Act 2 has not run end to end on 8 GPUs yet, so it is not for the stage.
  ```bash
  GLM_VX_TP_SPIN=0.05 host/build/glm-vx-serve --checkpoint $M --build gpu/build --front front/build/glm-vx-front \
    --tokenizer $M/tokenizer.json --tp 8 --max-context 34816 --token-budget 34816 --max-waiting 64 \
    --prefill-chunk 2048 --prefill-rows 2048 --prefill-attention mla_tc --prefill-wk bf16 --prefill-embed device \
    --port 8104
  ```

## Slide 1 (0:00–1:00)

Say three things:
- One request at a time, 8×H200, TP8, block FP8, the same as SGLang 0.5.22 without MTP.
- 8.06 ms per token against SGLang's 9.18, and the same GSM8K score with the same script.
- Every one of the 76 kernels the server runs is a Vx source file. Then: "Let me show you one of them."

## Act 1: GLM-5.3 streaming (1:00–2:00)

```bash
python3 nvidia-social/stream.py --url http://127.0.0.1:8104 --max-tokens 1500 \
  "Explain why register spills hurt tensor-core kernels on Hopper."
```

`stream.py` prints the text as it arrives, then the time to first token and the decode speed in ms/token. Ask for
about 1500 tokens: at 8 ms a token that streams for about 12 seconds, long enough to watch; 350 tokens would be over
in under 3 seconds.

What to say:
- "One request, on 8 H200s. No PyTorch, no vLLM, no SGLang: the server and every kernel it runs are Vx, including
  the all-reduces between the GPUs (a one-shot sum over NVLink, `tp_all_reduce.vx`)."
- Read the ms/token it prints. Expect about 8 ms (8.06 ms was InferenceX's median at 1k in and 1k out), but say
  "about", since a live run is one sample.

Don't:
- Say "no CUDA C" or "no NCCL": once a step, NCCL gathers each GPU's best next token (8 pairs of numbers).
- Race SGLang side by side. It needs a second 8×H200 box, and 8.06 against 9.18 ms is under half a second over 350
  tokens, too little to see.
- Start with a long prompt. The time to first token is behind SGLang's.

## Act 2: the compiler against hand-written PTX (2:00–4:30)

### Step 1: the two sources (about 40 s)

Open them side by side:
- `gpu/spawn/moe_mma/fp8_moe_mma16_down_at.vx`, **line 45**, with word wrap on: the hand-written warp body is one
  `llvm.inline_asm` string, 11.6 KB on one line, 408 PTX instructions. Scroll it once; that is the point.
- `gpu/spawn/moe_mma/fp8_moe_vxmm16_down_at.vx`, **lines 52–99**: the same warp body in 48 lines of Vx. The
  tensor-core work is line 96:
  ```rust
  acc[w] = (down[tile[w]] as f32) @ (xs[w] as f32);
  ```

Say: "Same job, the MoE down projection for one token. On the left, an expert wrote the PTX. On the right, a matmul
between a tile of FP8 weights in HBM and the activations in shared memory, and the compiler writes the PTX."

### Step 2: ptxas, registers and spills (about 60 s)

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
- "On an H200: 11.90 µs against 13.61, and the 12-layer decode step 3.4% faster." Those are the measured numbers from
  report.md §5.1; Act 2 doesn't rerun them.

### Step 3: Hopper's wgmma, without the asm (about 30 s)

```bash
$PTXAS -arch=sm_90a -v $K/wgmma/fp8_gemm_m64.hand-asm.ptx -o /tmp/w_hand.cubin 2>&1 | grep registers
$PTXAS -arch=sm_90a -v $K/wgmma/fp8_gemm_m64.nvvm-ops.ptx -o /tmp/w_ops.cubin 2>&1 | grep registers
diff <($NVDISASM /tmp/w_hand.cubin) <($NVDISASM /tmp/w_ops.cubin) && echo "BYTE-IDENTICAL SASS"
```

It prints `Used 227 registers` twice, then `BYTE-IDENTICAL SASS`.

Say: "The FP8 GEMM's wgmma was six asm blocks with 131 operand constraints. Now it is typed MLIR NVVM ops, and the
machine code is byte for byte the same." Then say it straight: this one matches the expert, it doesn't beat them, and
MLIR still prints `wgmma.mma_async` as inline asm text in the PTX. The compiler writes that text, not a person.

## If asked

- **Does the server you just showed run the plain-Vx kernel?** Not yet. Both MoE down kernels are Vx files; the
  published numbers use the one whose warp body is the 408-instruction PTX string. The plain-Vx one is on main behind
  `--moe-mma vx16`: 3.4% faster on a 12-layer decode step on one H200, not yet measured end to end on 8 GPUs.
- **Is it zero PTX?** No. On main, 18 places in 14 kernel files still have inline PTX. With `--moe-mma vx16`, the
  batch-1 decode step has 2 small ones: a routing helper of about 45 instructions (Vx has no ballot or `bfind` yet;
  five plain-Vx versions ran 0.4–27% slower) and one `%laneid` line (report.md §6).
- **"Hand-written"?** `gen_moe_mma.py` writes the string out, unrolling PTX that a person wrote: a person chose
  every one of the 408 instructions, and LLVM can't see inside the string.
- **Time to first token, many users at once, MTP?** Behind SGLang, or not measured like for like. Not claimed
  (report.md §2 and §4).
- **The kernel times, live?** `docs/benchmarks/2026-11-20-h200-moe-down/moe_down_bench.py --ptx DIR` on one H200,
  with the `moe_mma` kernels built. It prints both kernels' µs and that their outputs agree.
- **How do you keep LLVM from undoing this?** `gpu/spawn/ptx_pins.py` and `test_ptx_pins.py` pin the instruction
  forms, registers and spills of 20 kernels (the FP8 GEMMs and the indexer, not the MoE down kernels). They caught a
  16-byte load that LLVM split and that lost its `.nc` hint.
- **How do you debug kernels without a GPU?** The same Vx kernels run on a CPU, one thread a lane
  (`docs/blog/2026-11-16-testing-gpu-kernels-on-a-cpu.md`).

## What changed from the first draft

- Cut to fit 1 + 3–4 minutes: the microbenchmark is a Q&A answer now, since its numbers are already said, and the
  PTX-pin and CPU demos too.
- "412 instructions" was 412 statements: 4 of them are `.reg` declarations, so 408 instructions.
- No "no CUDA C" or "no NCCL" claim (NCCL gathers the next token once a step), no SGLang race, 1500 tokens instead
  of 350, and the server runs without `--moe-mma vx16`.
- `stream.py` is the client that prints ms/token; there was none.
- The kernel line numbers are main's (line 45, lines 52–99), and `ptxas`/`nvdisasm` have their full paths.
- `slides.pptx` is an older draft; present from `slides.pdf` or `slides.html`.
