# Changelog

## Unreleased

- `--prefill-wk bf16` is the default of `glm-vx-serve` and `glm_decode`: prefill runs the indexer's `wk` as SGLang
  does, on bfloat16 rows, so the default precision is no longer below SGLang's (#90). `--prefill-wk fp8` keeps
  v0.6.0's behaviour.
- The front end takes `"logprobs": null`, which InferenceX's client always sends; any other value is still a 400
  (#84).
- **The build needs no Python.** `gpu/spawn/build_kernel.sh` and `gpu/toolchain/build_ptx.sh` (bash and a POSIX awk:
  gawk, mawk or busybox) replace `gpu/spawn/build.py` and `gpu/toolchain/build_ptx.py`, with the same checks, and
  write the same PTX, cubins and manifests byte for byte. (`moe_group_count`'s PTX names its temporary source file in
  an assert message, so it differs between any two builds, as it did before.) The host builds find cuBLASLt with
  `host/find_cublaslt.c`, in `gpu/cublaslt.py`'s order. The kernel generators' `--check` moved from the build to the
  tests (`gpu/spawn/test_generated.py`). Python now runs only the tests and the reference engine.
- A new README, designed by agy, with a banner (`docs/assets/banner.svg`).
- `tests/test_vx_leaks.py` refuses `&f()?` in glm-vx's Vx: inside an `if`, vxc never frees the value it lends
  (vx-lang/Vx#4814; Vx frees it since vx-lang/Vx#5019). securl refuses the form too (`tools/check-vx-leaks.sh`). glm-vx
  had one, where `glm_decode` reads a kernel's manifest, not in an `if`, so it did not leak; it now binds the value to a
  name.
- **The front end leaked 784 bytes a request; it leaks none now** (`GET /v1/models`, built with the release's Vx). That
  Vx (8b955de6e) never frees a borrowed temporary with an `as` in or around it, such as `&lit("text" as *const u8, 4)`
  (fixed in Vx by vx-lang/Vx#4591, after 8b955de6e), nor one lent after an argument that borrows through an index,
  `same(&a[i].key, &lit(...))` (fixed in Vx by vx-lang/Vx#5019). glm-vx-serve's engine had such temporaries on its
  request path too: the scheduler's `submit`, `/health`'s fields, the front end's frames. The 30 literal helpers (`lit`,
  `push_lit`, `layer_name`, ...) now take a bare string literal, `lit("text", 4)`: 1232 calls lost their `as *const u8`,
  and 5 other places bind the value to a name first. `tests/test_vx_leaks.py` refuses both forms.
- **The front end refuses a control byte in a request's head** with 400: a bare CR or LF, a NUL, or a tab in the request
  line (RFC 9110, 5.5). It took them before, so `X: a\nContent-Length: 5` was one header to it and two to a proxy that
  ends a line at a bare LF, as Python's `http.server` does.
- **Fuzzing, as securl has:** `front/fuzz` has libFuzzer targets for HTTP heads, JSON, the request checks, the engine's
  frames and the tokenizer, built with AddressSanitizer (`front/fuzz/build.sh`, `front/fuzz/run.sh`). They found the two
  bugs above; `tests/test_front_libfuzzer.py` runs their corpus.
- **glm-vx builds with Vx a450a22f9** (main of 15 Dec), not 8b955de6e. It frees the temporaries that 8b955de6e leaks
  (vx-lang/Vx#4591, #5019), and it builds glm_decode and glm-vx-serve 10 to 15 times faster: Vx proves with its own
  solver library, which `scripts/build_solver_library.sh` builds and `scripts/pod_build_bundle.sh` now puts in the
  bundle. On one H200 ([docs/benchmarks/2026-12-18-h200-vx-a450](docs/benchmarks/2026-12-18-h200-vx-a450/README.md)),
  glm_decode wrote the same tokens and logits with both compilers in the 12-layer proxy of one rank, and glm-vx-serve
  gave the same replies. Three kernels were 2% to 5% slower with it; they give 8b955de6e's SASS again, and its times:
  `fp8_quant_rows` and `fp8_quant_groups` convert a whole number with `llvm.fptosi`, as a float's `as` now saturates,
  and `rmsnorm_pair` calls its row once. Vx v0.0.7 never finishes compiling `gpu/matvec_rows.vx`, and later main needed
  `pub` levels (below).
- **Then with Vx main baf1aa9ec** (18 Dec). In it, a struct, an enum, a trait or a constant is private to its file
  unless it has a level, and a field has a level to read it and one to change it (vx-lang/Vx#5349, #5388). glm-vx's
  files now give a `pub` level to what other files use: 69 structs, 7 enums and 374 fields, 184 of them `pub get`,
  which other files can read but not change. Six kernels that use a `&` tensor through atomics say so with
  `ensures atomic(t)` (vx-lang/Vx#5272): `tp_all_reduce`, `tp_sum_rmsnorm` and four of the indexer's top-k. Three
  methods of `gpu_sys` copy their state pointer before they borrow it `&mut`, which Vx now refuses through `&self`
  (E4006). The kernels are a450a22f9's: 163 of the 183 PTX files are the same bytes, and the other 20 differ only in a
  path inside an assert's message and assemble to the same SASS (ptxas 13.1, sm_90).

## 0.6.0 (2026-12-14)

The first tagged release. glm-vx serves GLM-5.3 (block FP8) on 8x H200 with tensor parallelism 8. Its GPU kernels, the
host program that launches them, its HTTP front end and its model reader are written in Vx; no Python runs when
`glm-vx-serve` serves. Website: <https://vx-lang.github.io/glm-vx/>.

### What it has

- **`glm-vx-serve`, the server in Vx** (#71, PRs #75-#79). It reads the checkpoint (`reader/`), drives the GPUs
  through the CUDA driver API (`host/gpu_sys`) and runs one process per GPU. The decode step is one CUDA graph a GPU,
  and the next token is chosen on the GPU. Its sums between GPUs are Vx collectives.
- **The front end in Vx** (`front/`, #68, PRs #70 and #74). It serves HTTP, tokenizes the prompt and decodes the
  reply. It is built with `--no-trusted-code`, so its connection handlers cannot open a file or a socket, and it passes
  only token ids to the engine, as fixed binary frames on pipes. Its API is a completion subset of OpenAI's:
  `/v1/completions`, `/v1/models` and `/health`.
- **Batched decode**, `--batch N` (#82, PR #99): one launch a kernel for all sequences of a step.
- **MTP speculative decoding**, `--mtp K` at batch 1 (#16, PR #96).
- **Prefill on the tensor cores:** MLA attention past `index_topk` (`--prefill-attention mla_tc`, #81, PR #91);
  embedding rows gathered on the GPU (`--prefill-embed device`, PR #97); the indexer's `wk` in BF16, as SGLang runs
  it (`--prefill-wk bf16`, #90, PR #94).
- **Kernels:** all 76 kernels `glm-vx-serve` launches are Vx source files. Inline PTX is left in 18 places in 14
  kernel files (99 places in 25 files before November), each one where the compiler's version measured slower on an
  H200. Hopper's `wgmma` is now MLIR's NVVM ops, with byte-identical SASS. `--moe-mma vx16` (opt-in) runs the decode
  step's MoE down projection as a plain Vx matmul, in place of 408 hand-written PTX instructions.
- **Security:** each class of SGLang's 45 published advisories (NVD, 2026-11-27) is ruled out by a compiler check or
  a test ([docs/SECURITY.md](docs/SECURITY.md)).

### Numbers

8x H200 SXM, GLM-5.3 in block FP8, `--tp 8`. The full tables and caveats are in the [README](README.md#numbers).

- **Batch 1, no speculative decoding:** 8.06 ms a token at 1k in / 1k out (glm-vx-serve, InferenceX client, 2 Dec),
  against SGLang 0.5.22's 9.18 ms. With the same client for both engines (19 Nov): 8.55 ms against 9.18 ms.
- **Batched decode** (10 Dec): 315.3 tok/s/GPU at 18.6 tok/s/user with 16 requests in flight, InferenceX 8k / 1k.
  InferenceX's published SGLang figure for GLM-5 is 788 tok/s/GPU at 30 tok/s/user.
- **MTP** (`--mtp 3`, 10 Dec): 100.5 tok/s/user, against 112.5 for plain batch-1 decoding.
- **GSM8K** (5-shot, 200 questions): 0.915 batched and 0.920 at batch 1. SGLang scored 0.915 and 0.935.

### Where it is behind

- Under load: about 3x behind SGLang's published throughput.
- MTP does not pay off yet. On one H200, the routed experts of the 4-token verify step take about 220 µs a layer
  against SGLang's 55 µs (#101).
- Time to first token: 0.25 s at 1k tokens against SGLang's 0.089 s.
- Context is capped at 65,536 tokens (#86). There is no chat API, no tool calls (#87), and no TLS or authentication.
- The default `--prefill-wk fp8` quantizes the prefill indexer's input, which SGLang does not. Pass
  `--prefill-wk bf16` to match SGLang's precision (#90).

### What was checked for this release

The 8x H200 numbers above ran on main `f4e9b6d` (10 Dec) and `cabed44` (2 Dec), built with Vx `8b955de6e`.
v0.6.0 has not run on 8 GPUs as tagged. Each change since `f4e9b6d` to what the server runs was checked on one
H200, in a 12-layer proxy of one rank, and wrote the same tokens
([docs/benchmarks/2026-12-11-h200-ptx-vs-vx](docs/benchmarks/2026-12-11-h200-ptx-vs-vx/README.md)).

On a CPU machine, a clean copy of the sources was built with Vx `8b955de6e` and ptxas 13.1:
- **Kernels:** every kernel built, 183 PTX files. Their code is the same as the build timed on one H200 on 11 Dec;
  one file differs only in a temporary folder's name inside an assert message.
- **Programs:** `glm-vx-front`, the reader, `glm_decode` and `glm-vx-serve` built.
- **Static check passed** (`host/decode/check_decode.py --static`). The input was a 4-layer slice of GLM-5.3 at rank 3
  of 8, with a 2999-token prompt and 2 decode steps. Against the Python engine's run, glm_decode matched on:
  - its 392 launches;
  - its uploads and buffers;
  - the weights it reads;
  - its rope table.
- **CPU tests** (`pytest tests kernels/test_backend.py`): 1063 passed and 308 skipped. The skipped tests need:
  - the GGML reference build, for the CPU GGUF path;
  - torch;
  - GLM's `tokenizer.json`.
- **Tokenizer and security tests:** run again with `tokenizer.json` given, the tokenizer, confinement and serving-path
  tests gave 29 passed and 1 skipped (it needs GSM8K's file).
- **Not run:** `pytest gpu`, the kernels on the CPU emulator.
