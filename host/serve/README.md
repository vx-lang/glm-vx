# The engine with no Python (#71, steps 5 and 6)

`host/build/glm-vx-serve` serves GLM over HTTP as `python -m glm_vx.server --backend vx-gpu-resident --front ...`
does, with no Python in any of its processes:

```
client --HTTP--> glm-vx-front (Vx) --frames on pipes--> glm-vx-serve rank 0 (Vx, GPU 0) --command lines on pipes--> glm-vx-serve --follower, ranks 1..N-1 (Vx, GPU r)
```

```sh
host/serve/build.sh   # after gpu/build.sh, gpu/spawn/build.sh, gpu/spawn/fp8_gemm/build.sh and front/build.sh
host/build/glm-vx-serve --checkpoint /models/GLM-5.3 --build gpu/build --front front/build/glm-vx-front \
  --tokenizer /models/GLM-5.3/tokenizer.json --tp 8 --max-context 33280 --token-budget 34000 \
  --prefill-chunk 2048 --prefill-rows 2048
```

The model runs under the README's serving options, the ones glm_decode implements (host/decode/README.md): one-shot
sums, device decode one step ahead, prefill in chunks of `--prefill-rows` with cuBLASLt, NCCL sums and grouped experts.
The flags are server.py's for that backend: `--host`, `--port`, `--tp`, `--max-context`, `--token-budget`,
`--max-waiting` (default 32), `--max-pending-events`, `--prefill-chunk`, `--prefill-attention mha_tc|mla_tc` (default
`mha_tc`), `--prefill-wk bf16|fp8` (default `bf16`; both in host/decode/README.md), and `--tokenizer` for the front end. Its
standard output gets server.py's two JSON lines (`preloaded_weight_bytes`, `listening`); standard error the front end's
restarts.

## MTP speculative decoding (`--mtp K`, #16; off by default)

`--mtp K` (1 to 7) serves greedy requests by MTP speculative decoding, as `ResidentGLM(mtp=True, mtp_drafts=K)` under
`ResidentSequenceModel` does. The MTP layer drafts tokens and one verify step checks them, so a step can emit several
tokens. The engine is glm_decode's (host/decode/README.md, "MTP speculative decoding"):
- **The prompt**: each prefill chunk is followed by its MTP rows. The last prompt token is a decode step, and its hidden
  state is kept for the MTP layer.
- **Each later step of a greedy request**: up to K drafts, never more than the request's tokens left minus one. One verify
  step checks the drafts against the model's own greedy tokens. The step emits the accepted drafts and the model's next
  token, each one checked for stop, length and backpressure as a decoded token is.
- No step is launched ahead.
- A sampled request takes one token per step from its logits, as without `--mtp`.

Each rank keeps its own copy of the sequence's MTP state. The followers get two more commands, Lockstep's:
- `F token 2`, the prompt's last token;
- `V token budget`, a speculative step.

The verify step's routed experts take e4m3 inputs, as SGLang's do. So the greedy tokens are close to plain greedy
decoding's, not guaranteed equal. On the CPU test model, `--mtp K` drafts by a fixed rule and its tokens are the plain
greedy ones (`tests/test_vx_engine.py`).

## What replaced what

| Python | Vx | What it does |
|---|---|---|
| `glm_vx/server.py` (`main`, `build_model`, `preloaded`) | `glm_serve/serve.vx` | the command line, the model, the preload, the JSON lines |
| `glm_vx/link.py` `FrontEnd`, `EngineLink` | `glm_serve/serve.vx`, `glm_serve/link.vx` | start the front end, read and check its frames, answer them, restart it (5 times in 60 s at most) |
| `glm_vx/scheduler.py` `Scheduler` | `glm_serve/sched.vx` | admission, the FIFO of waiting requests, the token budget, cancellation, backpressure, `/health`'s fields |
| `gpu/resident.py` `ResidentSequenceModel` | `glm_serve/sched.vx` | a greedy request's steps launched one ahead and rewound when not used; prefill in `prefill_rows` chunks |
| numpy's `default_rng(seed).choice` in `_sample` | `glm_serve/sample.vx` | PCG64 seeded through SeedSequence, the pairwise sum, choice |
| `gpu/tp_serve.py` `start`, `Lockstep`, `follower_main` | `glm_serve/serve.vx`, `glm_serve/device.vx` | start the followers, send them each call as Lockstep's line, replay it there, stop when one exits |
| `gpu/resident.py` `ResidentGLM`, `gpu/tp.py`, ... | `glm_decode` (steps 3 and 4) | the model on the GPUs |
| `subprocess`, `os.environ` | `proc_sys/proc.vx` | pipes, `posix_spawnp`, `waitpid`, `kill`, `setenv` |

Rights: `main` (`host/glm_serve.vx`) gives rank 0 `processes`, `files` and `network`, and its standard input and output
only with `--front -`; a follower gets its standard input (rank 0's commands), `files` and `network`. glm_serve,
glm_decode, reader and front build with `--no-trusted-code`; `host/build/glm-vx-serve-audit.txt` lists the trusted code:
gpu_sys, proc_sys, glm_kernels' device helpers (as glm_decode's audit does) and Vx's own core and std; none in glm_serve.

Differences from the Python engine:
- No tokenizer in the engine: a front end started with `--tokenizer` tokenizes and decodes. Without one, a text prompt
  is refused (`text needs --tokenizer`), as the Python engine with no tokenizer refuses it.
- Sampling's `exp` is correctly rounded; numpy's (AVX-512) differs from it in the last bit for about 5% of arguments.
  So a sampled token can differ from the Python engine's only when the draw falls within about 1e-16 of a boundary of
  the cumulative probabilities.
- A request's unread frames are counted where the writer to the front end is, so `backpressure` ends a request after
  1024 + `max_pending_events` - 1 frames the front end has not read, the Python link's queue plus the request's own.
- `--front -` serves the link on the program's own standard input and output, for tests.

## The checks

On a machine with no GPU, `--test-model VOCAB` serves a CPU model in place of the GPUs (`glm_serve/hash.vx`; the same
model in Python is `tests/vx_engine.py`'s HashResident, behind ResidentGLM's interface).
`tests/test_vx_engine.py` runs both engines on the same requests:
- **Sampling.** `host/build/sample_check` draws the same tokens as `Scheduler._sample` for 210 logit vectors (1 to
  154,880 entries, temperatures 0.05 to 3, seeds up to 2^64 - 1), 1,155 draws.
- **The link.** The same frames to `glm-vx-serve --front -` and to `EngineLink(Scheduler(ResidentSequenceModel(...)))`:
  each request's frames are the same, for greedy requests over five prefill chunk and row sizes, sampled ones, both
  mixed, EOS with and without `ignore_eos`, each refused value, waiting and busy, cancellation of a waiting and of the
  active request, and `/health`'s JSON. Malformed frames and an id in use end the link.
- **The followers.** With `--tp 3`, each follower gets the lines gpu/tp_serve.py's Lockstep writes for the same
  requests (`--command-log`), and the server stops when a follower exits.
- **`--mtp K`.** The CPU model's drafts (glm_serve/hash.vx's rule, which accepts all, some or none of a step's drafts)
  give each greedy request the plain greedy tokens, with the Python engine's frames. That holds for K = 1, 3, 5 and 7,
  for five prefill chunk and row sizes, and with one-token prompts and one-token requests. It also holds when a stop
  token comes among a step's accepted drafts, and with sampled requests mixed in. With `--tp 3`, the followers get
  Lockstep's `F token 2` and `V token budget` lines.
- **HTTP.** Through `front/build/glm-vx-front`, JSON and SSE replies, `/health` and `/v1/models` are the Python
  engine's (with `GLM_TOKENIZER_JSON`, text prompts too); a front end killed is replaced and the server serves on.

On GPUs (`compare_serve.py`): the same HTTP requests to `glm-vx-serve` and to `server.py --backend vx-gpu-resident
--front` with the README's options, on the 4-layer proxy at 8 ranks and at 1, give the same tokens and text: greedy,
streamed and sampled, on 16- and 2,100-token prompts ([evidence/h200-20261201-engine](../../evidence/h200-20261201-engine/README.md),
8x H200, 2026-12-01). Not run yet: GLM-5.3 itself, and its time per token against the Python host.
