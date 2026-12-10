# Live Demo Ideas: "Handing the PTX Back to the Compiler"

Designed to follow the 2-page slide deck (`slides.pdf` / `slides.html` / `slides.pptx`) for a tight **4–6 minute live demo** aimed at NVIDIA / GPU / systems / compiler engineers.

---

## Recommended 3-Act Live Demo (4–6 min)

### Act 1 — Live Batch-1 Streaming on 8×H200 (~60 s, backs up Slide 1)

- **Pre-warm before going on stage:** Start `glm-vx-serve --tp 8` on the 8×H200 pod ahead of time (weight preload is ~42 s and full startup ~180 s, per `data/2026-12-02-glm-vx-batch1-8xh200.log`).
- **What to show:** Send a live `/v1/completions` request (`"stream": true`, ~50–200 token prompt, ~300–500 output tokens) with a lightweight terminal HUD displaying live `tok/s` and `ms/tok` ticking at **~124 tok/s (~8 ms/tok)**.
  ```bash
  curl -N http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"prompt": "Explain why register spills hurt tensor-core kernels on Hopper.", "max_tokens": 350, "stream": true}'
  ```
- **Optional punch-up:** Split-screen the same prompt against SGLang 0.5.22 (batch 1, no MTP) so the audience visually sees `glm-vx` finish ~7–12% faster — while emphasizing there is **no PyTorch, vLLM, SGLang, or CUDA C** on the decode path.
- **Note:** Keep the prompt short (~50–200 tokens) so the live visual highlights decode speed rather than prefill/TTFT (which is still slower than SGLang).

---

### Act 2 — Live Compiler Proof: 1 Line of Vx → PTX → `ptxas` & `nvdisasm` (~2 min, backs up Slide 2)

Everything in this act runs in seconds and is completely verifiable on screen:

1. **Side-by-side source reveal:**
   - Open `gpu/spawn/moe_mma/fp8_moe_mma16_down_at.vx` (the 11.6 KB, 412-instruction single-line `llvm.inline_asm` wall) next to `gpu/spawn/moe_mma/fp8_moe_vxmm16_down_at.vx` line 96:
     ```rust
     acc[w] = (down[tile[w]] as f32) @ (xs[w] as f32);
     ```
2. **Live `ptxas` register & spill showdown** (using the PTX already in `nvidia-social/kernels/moe-down/`, or recompiled live with `vxc`):
   ```bash
   ptxas -arch=sm_90a -v nvidia-social/kernels/moe-down/hand-ptx.compiled.ptx -o /tmp/hand.cubin
   ptxas -arch=sm_90a -v nvidia-social/kernels/moe-down/vx-matmul.compiler.ptx -o /tmp/vx.cubin
   nvdisasm -c /tmp/hand.cubin | grep -c HMMA
   nvdisasm -c /tmp/vx.cubin | grep -c HMMA
   ```
   - Audience sees `ptxas` report live:
     - **Hand-written PTX:** 72 registers (`.maxnreg 72` cap), **136 B spill stores, 124 B spill loads**, 16 `HMMA`
     - **Vx `@`:** **52 registers**, **0 B spills**, 16 `HMMA`
3. **10-second Hopper `wgmma` mic-drop:**
   ```bash
   ptxas -arch=sm_90a -v nvidia-social/kernels/wgmma/fp8_gemm_m64.hand-asm.ptx -o /tmp/w_hand.cubin
   ptxas -arch=sm_90a -v nvidia-social/kernels/wgmma/fp8_gemm_m64.nvvm-ops.ptx -o /tmp/w_ops.cubin
   diff <(nvdisasm /tmp/w_hand.cubin) <(nvdisasm /tmp/w_ops.cubin) && echo "BYTE-IDENTICAL SASS"
   ```
   - Shows the 131-constraint inline-asm wall replaced by typed `nvvm.wgmma.*` ops producing an **empty `nvdisasm` diff** (1528 instructions, 227 registers).
   - *Disclose honestly:* MLIR's NVVM lowering still prints `wgmma.mma_async` as inline asm text in PTX (written by the compiler, not by hand); this matches an expert, it doesn't beat one.

---

### Act 3 — Live H200 A/B Microbenchmark (~60 s)

Run the L2-flushed TP8-rank MoE down benchmark (`6144 × 256 × 257`, `k = 9`) on a single H200:

```bash
.venv/bin/python docs/benchmarks/2026-11-20-h200-moe-down/moe_down_bench.py \
  --ptx gpu/build/spawn/moe_mma --rounds 3 --repeats 50
```

- Prints live JSON in a few seconds showing:
  - Numerical parity: `vxmm16_vs_mma16` `< 2e-5`
  - Kernel time: `vxmm16` **~11.9 µs** vs `mma16` **~13.6 µs** (0.874×)
  - Effective HBM bandwidth (`tb_per_s`)
- Optional alternative: `pytest gpu/test_moe_mma_hardware.py` to demonstrate numerical accuracy parity directly on the GPU.

---

## Bonus / Fallback Demos (Zero-GPU or Q&A)

### 1. PTX Pin Tests — Keeping LLVM Honest (`gpu/spawn/ptx_pins.py`)
- Ties directly to the *"split `ld.global.nc.v4` lost its `.nc` cache hint"* war story on Slide 2.
- Run `pytest gpu/spawn/test_ptx_pins.py` and show `gpu/spawn/ptx_pins.py`: CI pins every critical PTX instruction form (`mma`, `wgmma`, `ld.global.nc`, `shfl`, `cvt`), register count, and spill count per kernel so compiler changes can't silently regress performance.

### 2. Testing GPU Kernels on a Laptop CPU, Bit-for-Bit (`docs/blog/2026-11-16-testing-gpu-kernels-on-a-cpu.md`)
- Run `pytest gpu` (non-hardware tests) or the tiny CPU server (`python -m glm_vx.server --tiny --backend vx`) with no GPU attached.
- Explain how the exact same Vx GPU kernels run on a CPU via `gpu/testing/simt.cpp` (109 lines of C++, 1 OS thread per GPU lane) and `gpu/spawn/host.py`, including full CUDA-graph decode steps — a strong hook for engineers used to debugging CUDA only on rented GPU nodes.

---

## Demo-Day Checklist & Risk Mitigation

- [ ] **Pre-warm `glm-vx-serve --tp 8`** on the 8×H200 pod before the session starts (~3 min cold start).
- [ ] **Verify `nvidia-social/kernels/` + `ptxas`/`nvdisasm` locally** (or in a separate warm machine) so Act 2 and the PTX pin / CPU-emulator fallbacks work even if SSH to the 8×H200 pod drops.
- [ ] **Pre-stage 3 tmux panes** to avoid live typing long paths:
  1. Pane 1: Live `glm-vx-serve` streaming client (Act 1)
  2. Pane 2: Side-by-side `fp8_moe_mma16_down_at.vx` vs `fp8_moe_vxmm16_down_at.vx` (Act 2)
  3. Pane 3: `ptxas` / `nvdisasm` / `diff` + `moe_down_bench.py` (Acts 2 & 3)
- [ ] **Keep claims aligned with `nvidia-social/README.md`:** don't claim "zero" PTX, TTFT, batched throughput, or MTP.
