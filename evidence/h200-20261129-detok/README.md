# The front end's decoding against the engine's, served from one H200 (#68)

This ran on 2026-11-29 on a single Nebius H200 (gpu-h200-sxm, 1gpu-16vcpu-200gb; driver 580.196.07, CUDA 13.0), with
Vx main 8b955de6e built on the box. The script is `jdetok.sh`, and its client is `detok_compare.py`.

**Two servers.** Both are `python -m glm_vx.server --backend vx-gpu-resident --front .../glm-vx-front` on the same
checkpoint and the same GPU:
- **main** (d2cca80 with #73): the engine decodes the generated ids in Python and sends the text to the front end.
- **front-detok** (this branch): the front end decodes the ids in Vx, and the engine loads no tokenizer.

**Checkpoint.** A 4-layer FP8 GLM-5.3 proxy from `validation/write_proxy.py --layers 4`: GLM-5.3's geometry, with
3 dense layers and 1 MoE layer, and random weights. It has GLM-5.3's own `tokenizer.json`. The random weights make
the model emit a mix of scripts (Chinese, Japanese, Arabic, Cyrillic, Braille blanks, code), so it decodes many
multi-byte pieces.

**Cases.** 44 completions, each sent to main, then to front-detok:
- **8 string prompts** (ASCII, Chinese, Japanese, emoji, accents, code, whitespace, symbols), 48 tokens each. Each
  prompt is sent 4 ways:
  - glm-vx framing, plain and streamed;
  - OpenAI framing (with `model`), plain and streamed.
- **6 token-id prompts**, 64 tokens each: one greedy, and one sampled at temperature 1 with a seed and streamed.

**Result.** All 44 bodies are the same once the `timings` block is left out (`recompare.txt`). That covers:
- the token ids;
- the text, and each streamed event's text delta;
- `finish_reason` and `usage`.

The streams have 1174 events. Of these, 9 token events have an empty text delta, held back because the decoded
text was not yet stable. Main and front-detok hold back the same 9.

**Why the log says "44 differ".** `jdetok.log` reports "0 the same, 44 differ", but that is a bug in the client, not a
difference in the bodies. Its filter dropped keys containing `time`, and `timings` does not contain it. Each body
differed only in `timings.{prefill,decode,prefix,queued}_seconds`. `detok_compare.py` here has the fixed filter.
`python3 detok_compare.py --saved compare` re-checks the saved bodies (`compare/*.json`, each with the request and
both answers).

**Build note.** The first build of main's front end on the box failed with 368 E8006 errors ("cannot prove").
`jdetok.log` records it as `main front build rc=1`. The Ubuntu image has no `z3` binary, which vxc's prover runs.
After `apt-get install z3` (4.8.12), the front end built, before the servers started. front-detok's front end built
after that, with z3 present.
