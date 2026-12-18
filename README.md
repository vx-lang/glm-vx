<p align="center">
  <img src="docs/assets/banner.svg" alt="GLM-Vx — GLM-5.3 inference written in Vx on 8x H200" width="100%" />
</p>

<p align="center">
  <a href="https://vx-lang.github.io/glm-vx/"><img src="https://img.shields.io/badge/website-vx--lang.github.io%2Fglm--vx-3EC4C9?style=flat-square&labelColor=14161A" alt="Website: vx-lang.github.io/glm-vx" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-v0.6.0%20%C2%B7%202026--12--14-C8421B?style=flat-square&labelColor=14161A" alt="Release v0.6.0 (2026-12-14)" /></a>
  <a href="https://vxlang.org"><img src="https://img.shields.io/badge/written%20in-Vx-2D333E?style=flat-square&labelColor=14161A" alt="Written in Vx" /></a>
  <img src="https://img.shields.io/badge/8x%20H200-block%20FP8%20%C2%B7%20TP8-2D333E?style=flat-square&labelColor=14161A" alt="8x H200 block FP8 TP8" />
</p>

<p align="center">
  <strong>GLM-5.3 inference written in <a href="https://vxlang.org">Vx</a></strong> — GPU kernels, multi-GPU host, HTTP front end, and model reader.<br/>
  Serves block FP8 on 8x H200 (<code>--tp 8</code>). No Python, PyTorch, vLLM, SGLang or Transformers runs when it builds or serves.
</p>

<p align="center">
  <strong><a href="https://vx-lang.github.io/glm-vx/">Website</a></strong> <sub>(where glm-vx leads &amp; is behind, kernels, security model)</sub> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="nvidia-social/report.md">Benchmark Report</a> ·
  <a href="docs/SERVING-API.md">Serving API</a>
</p>

## Where it stands

**Status (`v0.6.0`, 2026-12-14).** GLM-5.3 in block FP8 on 8x H200 with `--tp 8`, measured against SGLang:

| Area | Status | Measured result | Caveats & SGLang comparison |
|---|---|---|---|
| **Batch-1 decode** *(no MTP)* | 🟢 **Leads** | **7–12% less time per output token** than SGLang 0.5.22 (e.g. **8.06 ms** vs 9.18 ms at 1k/1k) | **The one comparison where glm-vx leads.** 8 H200s, TP8, same FP8 weights, without speculative decoding. |
| **Under load** *(`--batch 16`)* | 🔴 **~3x behind** | **315.3 tok/s/GPU** at **18.6 tok/s/user** with 16 requests in flight (5.4x the unbatched 2 Dec server) | InferenceX 8k in / 1k out. InferenceX lists SGLang at **788 tok/s/GPU** at **30 tok/s/user**, for GLM-5. |
| **Speculative decoding** *(MTP)* | 🔴 **Behind** | **100.5 tok/s/user** (`--mtp 3`, batch 1) — slower than plain decoding's **112.5** | SGLang's published MTP numbers are **2.2–3.9 ms** a token. |
| **Prompt processing** *(TTFT)* | 🔴 **Behind** | **0.25 s** at 1k tokens vs SGLang's **0.089 s** | At 8k, TTFT fell from **9.45 s** to **1.55 s** between 2 and 10 Dec. |
| **Accuracy** *(GSM8K)* | ⚖️ **Same precision** | **0.915** (batched) and **0.920** (batch 1) vs SGLang's **0.915** and **0.935** | FP8 where SGLang uses FP8, nothing lower. `v0.6.0` quantized the prefill indexer's input by default (where SGLang does not); since then `--prefill-wk bf16` is the default (#90). |
| **Context & API** | ⚪ **Limited** | Max **65,536** tokens; `/v1/completions` subset only | Model allows **1,048,576** tokens (#86); no chat, no tool calls (#87), no TLS or authentication. |

#80 tracks each gap and its issue. #101 lists the kernels where SGLang is faster, by scenario.

## Numbers

All runs on **8x H200 SXM with NVLink**, GLM-5.3 in block FP8, `--tp 8`. `tok/s/GPU` counts input and output tokens; `tok/s/user` is `1000 / time per output token`. Full commands, logs, and caveats are in [nvidia-social/report.md](nvidia-social/report.md).

> **Which build ran.** Batched and MTP ran on main `f4e9b6d` (10 Dec); `glm-vx-serve` batch-1 ran on `cabed44` (2 Dec), before batched decode and MTP were merged. Both were built with Vx `8b955de6e`. `v0.6.0` itself has not run on 8 GPUs (a batch-1 rerun on 10 Dec lost its model files mid-job); each change since `f4e9b6d` to what the server runs was checked on one H200 in a 12-layer proxy of one rank and wrote the same tokens ([docs/benchmarks/2026-12-11-h200-ptx-vs-vx](docs/benchmarks/2026-12-11-h200-ptx-vs-vx/README.md)).

### Batch 1, without speculative decoding

| Workload, one request at a time | glm-vx | SGLang 0.5.22, no MTP | glm-vx's lead |
|---|---|---|---|
| 1k in / 1k out, InferenceX client (2 Dec, `glm-vx-serve`) | **8.06 ms** (124.1 tok/s/user) | 9.18 ms (108.9 tok/s/user) | 12% less time a token |
| 1000 in / 1000 out, SGLang's client (19 Nov, Python host) | **8.55 ms** | 9.18 ms | 7% less |
| ShareGPT, 50 conversations, SGLang's client (19 Nov, Python host) | **8.34 ms** | 9.00 ms | 7% less |
| 8k in / 1k out, InferenceX client (2 Dec, `glm-vx-serve`) | **8.89 ms** (112.5 tok/s/user) | not run at 8k: 9.18 ms at 1k, 9.43 ms at 32k | |
| Time to first token, ~1k tokens | 0.25 s (2 Dec) | 0.089 s | SGLang 2.8x faster |

<sub>
SGLang ran without speculative decoding (its default) on another 8x H200 VM of the same type (18 Nov); its published GLM configurations use MTP. The 19 Nov rows use the same client for both engines (strictest like-for-like); the 2 Dec InferenceX client uses prompt lengths 0.8–1x vs SGLang's exact 1000 tokens. 10 of 10 replies from <code>glm-vx-serve</code> were token-identical to the Python engine's (2 Dec).
</sub>

### Under load, as InferenceX measures

InferenceX 8k in / 1k out (InferenceX client, fixed-sequence method: prompts 0.8–1x of the lengths, 10x the concurrency in prompts), `glm-vx-serve --batch 16`, 10 Dec ([log](nvidia-social/data/2026-12-10-glm-vx-batched-8xh200.log)):

| Concurrency | tok/s/GPU | tok/s/user | Time to first token, median |
|---|---|---|---|
| 1 | 50.4 | 48.7 | 1.55 s |
| 4 | 157.0 | 38.0 | 1.55 s |
| 8 | 236.1 | 28.7 | 1.61 s |
| 16 | 315.3 | 18.6 | 1.62 s |
| *SGLang FP8, GLM-5, InferenceX's page* | *788 / 572 / 395* | *30 / 50 / 75* | |

<sub>
The SGLang row is InferenceX's published data for GLM-5 on H200 (2026-03-19 to 05-19), not our measurement; its parallel setup may differ, and the page is marked "Unofficial Deployment ... may be modified or out of date". One request on the batching server makes 48.7 tok/s/user vs the batch-1 server's 112.5 (a single request should run the batch-1 step instead). Batched decode quantizes activations to e4m3 for block-FP8 GEMMs, as SGLang does, so its tokens differ from batch 1's; GSM8K (5-shot, 200 questions, 16 at a time): 0.915.
</sub>

<details>
<summary><strong>More numbers: MTP, prompt TTFT, and single-H200 kernels vs SGLang</strong></summary>

- **Speculative decoding (MTP):** `--mtp 3`, batch 1, InferenceX 8k / 1k at concurrency 1 (10 Dec): **100.5 tok/s/user**, time to first token 2.13 s, GSM8K 0.92 (100 questions), compared to plain decoding's 112.5. On one H200, the 4-token verify step's routed experts take about 220 µs a layer against SGLang's 55 µs (#101).
- **Prompt TTFT at 8k & 32k:** Time to first token at 8k dropped from 9.45 s (2 Dec) to 1.55 s on the batching server at one request (10 Dec, tensor-core MLA prefill, `--prefill-attention mla_tc`). At 32k SGLang takes 2.62 s; `glm-vx-serve` was not run at 32k.
- **Single-H200 kernels vs SGLang 0.5.22** *(times kernels, not serving — one TP8 rank in CUDA graphs against Triton `fused_moe` and DeepGEMM)*: at 1 token (batch-1 decode), glm-vx takes **0.59–0.77x** SGLang's time and is closer to a float64 reference (no activation quantization). With more tokens a step SGLang takes over: its MoE from 2 tokens, its dense GEMMs from 4 or 8 ([docs/benchmarks/2026-12-11-h200-vs-sglang-kernels](docs/benchmarks/2026-12-11-h200-vs-sglang-kernels/README.md)).

</details>

## How Vx is used

```mermaid
flowchart TB
  subgraph build ["Build time"]
    src["Kernels written in Vx<br/>gpu/spawn/*.vx, gpu/*.vx"] --> vxc["vxc<br/>Vx to MLIR to LLVM NVPTX"]
    vxc --> ptx["PTX + a manifest a kernel<br/>(parameters, launch shape)"]
    vxc --> emu["CPU builds of the same kernels<br/>(tests on a CPU emulator)"]
  end
  subgraph host ["Run time: Vx, one process per GPU (host/build/glm-vx-serve)"]
    api["glm-vx-front<br/>HTTP, the tokenizer"] -- "frames on pipes" --> sched["rank 0: scheduler, sampling<br/>(host/glm_serve)"]
    sched --> r0["rank 0: the model<br/>(host/glm_decode)"]
    r0 -- "the same command each step" --> rn["ranks 1-7: the model"]
    r0 --> rt["host/gpu_sys<br/>CUDA driver API, CUDA graphs"]
    rn --> rt
  end
  ckpt[("GLM-5.3 checkpoint<br/>block FP8")] --> r0
  ckpt --> rn
  ptx --> rt
  rt --> gpus["8x H200"]
  rt --> lt["cuBLASLt<br/>(dense FP8 GEMMs: the prompt, batched decode)"] --> gpus
  gpus --- ar["sums between the GPUs<br/>Vx collectives (NCCL), CUDA IPC"]
```

- **Every glm-vx GPU kernel is Vx source (no CUDA C):** all 76 kernels `glm-vx-serve` launches (decode matvecs, MLA attention, the DSA indexer and its top-k, routed experts, norms, the one-launch all-reduce) are compiled to PTX by `vxc`, most from `spawn` blocks with `across` loops ([gpu/spawn](gpu/spawn/README.md)). `gpu/spawn/build_kernel.sh` checks each PTX against its manifest. The only library GPU code is cuBLASLt (dense FP8 GEMMs for prompts and batched decode) and NCCL under Vx's collectives.
- **CUDA-graph decode & CPU-emulated tests:** Each decode step is one CUDA graph per GPU, the next token is chosen on the GPU (`device_decode`), and prompts run in chunks of up to 2048 tokens. The same kernels build for CPU so most kernel tests run on a CPU emulator (`gpu/test_*_hardware.py` run on a GPU).
- **Standalone Vx server + Python reference:** `host/build/glm-vx-serve` reads the checkpoint, drives the CUDA driver API with one process per GPU, and serves `/v1/completions` through `glm-vx-front`. The Python host (`glm_vx/`, `gpu/`) stays as the reference the Vx host is checked against, and drives the tests and benchmarks.

<details>
<summary><strong>Inline PTX (18 sites left) & plain-Vx matmul beating hand-written PTX</strong></summary>

- **Inline PTX only where it measured faster:** Where Vx cannot yet emit an instruction or the compiler's output measured slower, a kernel embeds inline PTX in an `mlir!` block — down from 99 sites in 25 kernel files before November to **18 in 14** on main (plus 4 hardware probes). No kernel is written entirely in PTX. On one H200 (11 Dec), each served kernel with hand-written PTX was timed as PTX and as Vx (same tokens and logits): where main runs Vx it is as fast or faster (MoE down projection **0.772x**, prefill indexer **0.862x**, the rest **0.970–1.002x**), while the pieces kept as PTX were **0.7–5.6%** slower as Vx ([data](docs/benchmarks/2026-12-11-h200-ptx-vs-vx/README.md), [report §6](nvidia-social/report.md#6-where-hand-written-ptx-is-left-and-why)). Hopper's `wgmma` now uses MLIR's NVVM ops with byte-identical SASS.
- **Plain-Vx matmul beats hand-written PTX:** `--moe-mma vx16` replaces 408 hand-written PTX instructions in the decode MoE down projection with 48 lines of Vx using one `@` matmul: **11.90 µs** vs 13.61 µs alone (**0.874x**, [data](docs/benchmarks/2026-11-20-h200-moe-down/)) and **7.20 µs** vs 9.32 µs in the decode step (**0.772x**), with no register spills. It stays off by default until an 8-GPU batch-1 and GSM8K run (the 8x H200 numbers above ran with the PTX kernel).

</details>

## Run

**Prerequisites (8x H200):** Linux, an NVIDIA driver and CUDA `ptxas` (tested with CUDA 13.0, driver 580), LLVM 22 with MLIR and clang, and Vx `a450a22f9` (Vx main of 15 Dec), built with `cargo build --release` and then `scripts/build_solver_library.sh target/release/vxc`: `vxc` proves with that library. Later Vx needs `pub` on what glm-vx's files share, which glm-vx does not have yet, and Vx v0.0.7 never finishes compiling `gpu/matvec_rows.vx`. The 2 and 10 Dec numbers, and `v0.6.0`, were built with Vx `8b955de6e`. The build is bash and awk: no Python. Python 3.10+ runs the tests and the reference engine.

### 8x H200 (`glm-vx-serve`)

```sh
export VXC=/path/to/vxc PTXAS=$(command -v ptxas) PTXAS_ARCH=sm_90
gpu/build.sh && gpu/spawn/build.sh && gpu/spawn/fp8_gemm/build.sh      # PTX + manifests in gpu/build/

export VX_DISPATCH_LIB=/path/to/libvx_cuda_dispatch.so   # from the vxc build: Vx's CUDA runtime and collectives
front/build.sh && host/serve/build.sh                    # glm-vx-front, and glm-vx-serve

# batch 1 (the 2 Dec numbers)
host/build/glm-vx-serve --checkpoint /models/GLM-5.3 --build gpu/build --front front/build/glm-vx-front \
  --tokenizer /models/GLM-5.3/tokenizer.json --tp 8 --max-context 65536 --token-budget 66560 --prefill-chunk 2048 \
  --prefill-rows 2048

# batched decode, 16 sequences a step (the 10 Dec numbers). The MTP numbers: --mtp 3 in place of --batch 16,
# with --token-budget 9472
host/build/glm-vx-serve --checkpoint /models/GLM-5.3 --build gpu/build --front front/build/glm-vx-front \
  --tokenizer /models/GLM-5.3/tokenizer.json --tp 8 --max-context 9472 --token-budget 262144 --max-waiting 64 \
  --prefill-chunk 2048 --prefill-rows 2048 --prefill-attention mla_tc --prefill-wk bf16 --prefill-embed device \
  --batch 16
```

Options: [host/serve/README.md](host/serve/README.md) · API (prompts, sampling, streaming, OpenAI framing): [docs/SERVING-API.md](docs/SERVING-API.md). The server binds loopback with no authentication or TLS.

### CPU quickstart (tiny random model, no GPU)

```sh
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'
VXC=/path/to/vxc kernels/build.sh
.venv/bin/python -m glm_vx.server --tiny --backend vx
curl http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":[1,2,3],"max_tokens":8,"stream":true}'
```

<details>
<summary><strong>Python reference engine (batch 1 only, 19 Nov configuration)</strong></summary>

```sh
.venv/bin/python -m glm_vx.server --backend vx-gpu-resident --checkpoint /models/GLM-5.3 \
  --front front/build/glm-vx-front --tokenizer /models/GLM-5.3/tokenizer.json --tp 8 --max-context 33280 \
  --token-budget 34000 --prefill-chunk 2048 \
  --tp-option moe_down2=true --tp-option fuse_router=true --tp-option device_decode=true --tp-option moe_mma=true \
  --tp-option fuse_mla_q=true --tp-option topk_bitmap=true --tp-option prefill_rows=2048 \
  --tp-option 'prefill_gemm="cublaslt"' --tp-option 'prefill_sum="nccl"' --tp-option 'prefill_moe="grouped"' \
  --tp-option 'prefill_attention="mha_tc"'
```

Logs: [evidence/h200-20261119-z35](evidence/h200-20261119-z35/README.md), [z36](evidence/h200-20261119-z36/README.md). `gpu/tp_serve.py`'s `OPTIONS` hold the decode kernel defaults; each option is described in `gpu/resident.py`.

</details>

## Where things are

| Path | Role |
|---|---|
| `host/` | Vx host: `glm_serve` (scheduler, sampling, followers), `glm_decode` (model on GPUs), `gpu_sys` (CUDA), `proc_sys` (processes); [host/README.md](host/README.md) |
| `front/`, `reader/` | Vx HTTP front end (HTTP, tokenizer) and checkpoint folder reader |
| `gpu/spawn/`, `gpu/*.vx` | Vx GPU kernels; `gpu/spawn/build_kernel.sh` builds PTX + manifests (`gpu/*.vx` are the first GPU kernels, built by `gpu/toolchain/build_ptx.sh`) |
| `glm_vx/` | Python reference engine: server, scheduler, checkpoint reader, and NumPy model |
| `gpu/resident.py`, `gpu/tp.py`, `gpu/tp_serve.py`, `gpu/runtime.py` | Python GPU model (`ResidentGLM`), TP sharding/ranks/sums, and ctypes CUDA driver + CUDA graphs |
| `kernels/` | Vx CPU kernels (tiny model and GGUF CPU path) |
| `validation/`, `benchmarks/`, `evidence/`, `docs/` | Checks/profiles against NumPy and official code, serving benchmarks & SGLang setup, dated GPU run logs, and plans/write-ups |

**Tests** (Python, in the `.venv` above): `pytest tests kernels/test_backend.py` (CPU) · `pytest gpu` (kernels on the CPU emulator built by `gpu/testing/build_simt.sh`; `*_hardware` tests require a GPU).

## What's next

All tracked in #80:
- Kernels where SGLang is faster under MTP and batched decode (#101)
- Time to first token
- Context past 65,536 tokens (#86)
- Chat API and tool calls (#87)

---

<sub>
<strong>Background:</strong> glm-vx began as a CPU engine that ran the full GLM-5.3 GGUF checkpoint through all 78 layers (<a href="docs/GGUF.md">docs/GGUF.md</a>, <a href="REPORT.md">REPORT.md</a>, <a href="docs/OPTIMIZATION-PROGRESS.md">docs/OPTIMIZATION-PROGRESS.md</a>). GPU bring-up notes: <a href="docs/GPU-BRINGUP.md">docs/GPU-BRINGUP.md</a>, <a href="gpu/README.md">gpu/README.md</a>.
</sub>
