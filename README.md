# GLM-Vx

GLM-5.3 inference written in [Vx](https://vxlang.org): the GPU kernels, the host program that launches them, the
HTTP front end and the model reader. `host/build/glm-vx-serve` reads the checkpoint, launches the kernels through
the CUDA driver API, runs one process per GPU for tensor parallelism and serves an OpenAI-style `/v1/completions` API
through the Vx front end. No Python, PyTorch, vLLM, SGLang or Transformers runs when it serves. The Python host
(`glm_vx/`, `gpu/`) stays: the Vx host is checked against it, and the tests and benchmarks use it.

**Website: <https://vx-lang.github.io/glm-vx/>**: where glm-vx leads, where it is behind, its kernels and its
security model. Changes by release: [CHANGELOG.md](CHANGELOG.md).

**Status (v0.6.0, 2026-12-14).** GLM-5.3 in block FP8 serves on 8x H200 with `--tp 8`. Measured against SGLang:
- **At batch 1, without speculative decoding, glm-vx is faster:** 7-12% less time per output token than SGLang
  0.5.22, on 8 H200s with TP8 and the same FP8 weights. That is the one comparison where it leads.
- **Under load it is about 3x behind.** Batched decode (`--batch 16`) makes 315.3 tok/s/GPU at 18.6 tok/s/user with
  16 requests in flight (InferenceX 8k in / 1k out), 5.4x the unbatched server of 2 Dec. InferenceX lists SGLang at
  788 tok/s/GPU at 30 tok/s/user, for GLM-5.
- **Speculative decoding (MTP) does not pay off yet:** `--mtp 3` gives 100.5 tok/s/user at batch 1, less than plain
  decoding's 112.5. SGLang's published MTP numbers are 2.2-3.9 ms a token. #101 lists the kernels where SGLang is
  faster, by scenario.
- **Prompt processing is behind:** time to first token is 0.25 s at 1k tokens against SGLang's 0.089 s. At 8k it
  fell from 9.45 s to 1.55 s between 2 and 10 Dec.
- **Accuracy:** GSM8K 0.915 (batched) and 0.920 (batch 1) against SGLang's 0.915 and 0.935. The precision is
  SGLang's (FP8 where SGLang uses FP8, nothing lower) with `--prefill-wk bf16`; the default, `fp8`, quantizes the
  prefill indexer's input where SGLang does not (#90).
- **It cannot serve past 65,536 tokens of context** (the model allows 1,048,576), and it serves a completion subset
  of OpenAI's API: no chat, no tool calls, no TLS or authentication.

#80 tracks each gap and its issue.

## Numbers

All on 8x H200 SXM with NVLink, GLM-5.3 in block FP8, `--tp 8`. tok/s/GPU counts input and output tokens;
tok/s/user is 1000 / time per output token. The commands, logs and caveats of each number are in
[nvidia-social/report.md](nvidia-social/report.md).

**Which build ran.** The batched and MTP numbers ran on main `f4e9b6d` (10 Dec); the glm-vx-serve batch-1 numbers ran
on `cabed44` (2 Dec), before batched decode and MTP were merged. Both were built with Vx `8b955de6e`. v0.6.0 itself has
not run on 8 GPUs: a batch-1 rerun on 10 Dec lost its model files mid-job. Each change since `f4e9b6d` to what the
server runs was checked on one H200, in a 12-layer proxy of one rank, and wrote the same tokens
([docs/benchmarks/2026-12-11-h200-ptx-vs-vx](docs/benchmarks/2026-12-11-h200-ptx-vs-vx/README.md)).

### Batch 1, without speculative decoding

| workload, one request at a time | glm-vx | SGLang 0.5.22, no MTP | glm-vx's lead |
|---|---|---|---|
| 1k in / 1k out, InferenceX client (2 Dec, glm-vx-serve) | **8.06 ms** (124.1 tok/s/user) | 9.18 ms (108.9 tok/s/user) | 12% less time a token |
| 1000 in / 1000 out, SGLang's client (19 Nov, Python host) | **8.55 ms** | 9.18 ms | 7% less |
| ShareGPT, 50 conversations, SGLang's client (19 Nov, Python host) | **8.34 ms** | 9.00 ms | 7% less |
| 8k in / 1k out, InferenceX client (2 Dec, glm-vx-serve) | **8.89 ms** (112.5 tok/s/user) | not run at 8k: 9.18 ms at 1k, 9.43 ms at 32k | |
| time to first token, ~1k tokens | 0.25 s (2 Dec) | 0.089 s | SGLang 2.8x faster |

- SGLang ran without speculative decoding (its default), on another 8x H200 VM of the same type (18 Nov). Its
  published GLM configurations use MTP.
- The 19 Nov rows use the same client for both engines: the strictest like-for-like comparison. The 2 Dec client
  (InferenceX, prompt lengths 0.8-1x) differs from SGLang's (exactly 1000 tokens).
- 10 of 10 replies from glm-vx-serve were token-identical to the Python engine's (2 Dec).

### Under load, as InferenceX measures

InferenceX 8k in / 1k out with InferenceX's own client and fixed-sequence method (prompts 0.8-1x of the lengths, 10x
the concurrency in prompts), glm-vx-serve `--batch 16`, 10 Dec
([log](nvidia-social/data/2026-12-10-glm-vx-batched-8xh200.log)):

| concurrency | tok/s/GPU | tok/s/user | time to first token, median |
|---|---|---|---|
| 1 | 50.4 | 48.7 | 1.55 s |
| 4 | 157.0 | 38.0 | 1.55 s |
| 8 | 236.1 | 28.7 | 1.61 s |
| 16 | 315.3 | 18.6 | 1.62 s |
| *SGLang FP8, GLM-5, InferenceX's page* | *788 / 572 / 395* | *30 / 50 / 75* | |

- The SGLang row is InferenceX's published data for GLM-5 on H200 (2026-03-19 to 05-19), not our measurement; its
  parallel setup may differ, and the page is marked "Unofficial Deployment ... may be modified or out of date".
- One request on the batching server makes 48.7 tok/s/user against the batch-1 server's 112.5: a single request
  should run the batch-1 step instead.
- Batched decode quantizes its activations to e4m3 for the block-FP8 GEMMs, as SGLang does, so its tokens differ from
  batch 1's. GSM8K (5-shot, 200 questions, 16 at a time): 0.915.

### Speculative decoding (MTP) and prompts

- `--mtp 3`, batch 1, InferenceX 8k / 1k at concurrency 1 (10 Dec): **100.5 tok/s/user**, time to first token 2.13 s,
  GSM8K 0.92 (100 questions). Plain decoding gives 112.5. On one H200, the 4-token verify step's routed experts take
  about 220 µs a layer against SGLang's 55 µs (#101).
- Time to first token at 8k: 9.45 s (2 Dec), 1.55 s on the batching server at one request (10 Dec, tensor-core MLA
  prefill, `--prefill-attention mla_tc`). At 32k SGLang takes 2.62 s; glm-vx-serve was not run at 32k.

### Kernels against SGLang's, on one H200

These time kernels, not serving. Run the GPU work of one TP8 rank of GLM-5.3 on the same inputs with glm-vx's
kernels and with SGLang 0.5.22's H200 path (Triton `fused_moe`, DeepGEMM), each in CUDA graphs. At one token
(batch-1 decode) glm-vx takes 0.59-0.77x SGLang's time and is closer to a float64 reference, as it does not
quantize activations. With more tokens a step SGLang's kernels take over: its MoE from 2 tokens, its dense GEMMs from
4 or 8.
[docs/benchmarks/2026-12-11-h200-vs-sglang-kernels](docs/benchmarks/2026-12-11-h200-vs-sglang-kernels/README.md)

## How Vx comes into play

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

- **Every glm-vx GPU kernel is Vx source**: the decode step's matvecs, MLA attention, the DSA indexer and its top-k,
  the routed experts, the norms and the one-launch all-reduce. The only other GPU code is in libraries: cuBLASLt for
  the dense FP8 GEMMs of the prompt and of batched decode, and NCCL under Vx's collectives. Most kernels use Vx's GPU model (`spawn` blocks with `across` loops over
  blocks, subgroups and lanes; [gpu/spawn](gpu/spawn/README.md)). `vxc` compiles them to PTX itself; there is no
  CUDA C. `gpu/spawn/build.py` checks each PTX against its manifest, and the host launches it from that manifest.
- **The decode step is one CUDA graph** a GPU, and the next token is chosen on the GPU (`device_decode`). The
  prompt runs in chunks of up to 2048 tokens; its dense FP8 GEMMs call cuBLASLt.
- **The same kernels build for the CPU**, so most kernel tests run on a CPU emulator; `gpu/test_*_hardware.py` run
  them on a GPU.

**Inline PTX: little is left, and only where it measured faster.** Where Vx cannot yet generate an instruction, or
the compiler's version measured slower, a kernel embeds inline PTX in an `mlir!` block. Before November there were 99
such places in 25 kernel files; on main there are 18 in 14 (plus 4 hardware probes). No kernel is written entirely in
PTX: all 76 kernels glm-vx-serve launches are Vx source files. On one H200 (11 Dec), each served kernel that had
hand-written PTX was timed as PTX and as Vx, with the same tokens and logits. Where main runs the Vx version it is as
fast or faster: the MoE down projection 0.772x, the prefill indexer 0.862x, the rest 0.970-1.002x. The pieces main
keeps as PTX were 0.7-5.6% slower as Vx
([data](docs/benchmarks/2026-12-11-h200-ptx-vs-vx/README.md),
[report §6](nvidia-social/report.md#6-where-hand-written-ptx-is-left-and-why)). Hopper's `wgmma` is MLIR's NVVM ops
now, with byte-identical SASS.

**A matmul in plain Vx beats the inline PTX.** `--moe-mma vx16` runs the decode step's MoE down projection as 48
lines of Vx whose tensor-core work is one `@` matmul, in place of a kernel of 408 hand-written PTX instructions:
11.90 µs against 13.61 µs alone (0.874x, [data](docs/benchmarks/2026-11-20-h200-moe-down/)) and 7.20 µs against 9.32
µs in the decode step (0.772x), with no register spills. It stays off by default until an 8-GPU batch-1 and GSM8K
run; the 8x H200 numbers above ran with the PTX kernel.

## Run

**GPU (8x H200).** Linux, an NVIDIA driver and CUDA's `ptxas` (tested with CUDA 13.0, driver 580), Python 3.10+,
LLVM 22 with MLIR, and Vx `8b955de6e`, the compiler of the 2 and 10 Dec runs (other Vx versions are not tested
with v0.6.0).

```sh
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'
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

glm-vx-serve's options are in [host/serve/README.md](host/serve/README.md); Python is used to build
(`gpu/spawn/build.py` checks each PTX against its manifest) and for the tests. The Python engine (the reference,
batch 1 only), with the options of the 19 Nov numbers, is

```sh
.venv/bin/python -m glm_vx.server --backend vx-gpu-resident --checkpoint /models/GLM-5.3 \
  --front front/build/glm-vx-front --tokenizer /models/GLM-5.3/tokenizer.json --tp 8 --max-context 33280 \
  --token-budget 34000 --prefill-chunk 2048 \
  --tp-option moe_down2=true --tp-option fuse_router=true --tp-option device_decode=true --tp-option moe_mma=true \
  --tp-option fuse_mla_q=true --tp-option topk_bitmap=true --tp-option prefill_rows=2048 \
  --tp-option 'prefill_gemm="cublaslt"' --tp-option 'prefill_sum="nccl"' --tp-option 'prefill_moe="grouped"' \
  --tp-option 'prefill_attention="mha_tc"'
```

([evidence/h200-20261119-z35](evidence/h200-20261119-z35/README.md), [z36](evidence/h200-20261119-z36/README.md));
`gpu/tp_serve.py`'s `OPTIONS` are the decode kernels' defaults. Each option is described in `gpu/resident.py`.

**CPU, a tiny random model (no GPU).**

```sh
VXC=/path/to/vxc kernels/build.sh
.venv/bin/python -m glm_vx.server --tiny --backend vx
curl http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":[1,2,3],"max_tokens":8,"stream":true}'
```

The API (prompts, sampling, streaming, OpenAI framing) is in [docs/SERVING-API.md](docs/SERVING-API.md). The server
binds loopback and has no authentication or TLS.

## Where things are

| path | what |
|---|---|
| `host/` | the Vx host: `glm_serve` (the engine: scheduler, sampling, followers), `glm_decode` (the model on the GPUs), `gpu_sys` (CUDA), `proc_sys` (processes); [host/README.md](host/README.md) |
| `front/`, `reader/` | the Vx front end (HTTP, the tokenizer) and the model folder's reader |
| `glm_vx/` | the Python engine (the reference): the server, the scheduler, the checkpoint reader and a NumPy model |
| `gpu/resident.py` | `ResidentGLM`, the GPU model: weights, caches and activations on the device |
| `gpu/tp.py`, `gpu/tp_serve.py` | tensor parallelism: the sharded weights, the rank processes, the sums |
| `gpu/runtime.py` | the CUDA driver API through ctypes, CUDA graphs |
| `gpu/spawn/` | the GPU kernels in Vx, built to PTX and manifests by `build.py` |
| `gpu/*.vx` | the first GPU kernels in Vx |
| `kernels/` | the CPU kernels in Vx (the tiny model, the GGUF CPU path) |
| `validation/` | GPU checks and profiles against NumPy models and the official code |
| `benchmarks/` | serving benchmarks and the SGLang setup |
| `evidence/` | each GPU run's scripts, logs and results, by date |
| `docs/` | plans and write-ups |

Tests: `pytest tests kernels/test_backend.py` (CPU), `pytest gpu` (the kernels on the CPU emulator, built by
`gpu/testing/build_simt.sh`; the `*_hardware` tests need a GPU).


## What's next

The gaps above, each with its issue (#80 lists them): the kernels where SGLang is faster under MTP and batched decode
(#101), time to first token, context past 65,536 tokens (#86), the chat API and tool calls (#87), and the prefill
indexer's precision by default (#90).

The project began as a CPU engine: the full GLM-5.3 GGUF checkpoint ran on the CPU through all 78 layers
([docs/GGUF.md](docs/GGUF.md), [REPORT.md](REPORT.md), [docs/OPTIMIZATION-PROGRESS.md](docs/OPTIMIZATION-PROGRESS.md)).
The GPU bring-up is in [docs/GPU-BRINGUP.md](docs/GPU-BRINGUP.md) and [gpu/README.md](gpu/README.md).
