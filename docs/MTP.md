# MTP speculative decoding in the Vx engine (#16)

At concurrency 1, MTP is the largest gap to SGLang left: on our 8x H200 (z61), SGLang with its MTP layer
(EAGLE, 5 steps, 6 draft tokens) takes 2.19 / 3.86 / 2.27 ms a token on W1 / ShareGPT / W3, and we take
8.52 / 8.30 / 9.54 without MTP. Its rounds accept a median of 3.9-4.0 tokens.

## What exists

The Python engine has the whole design. It was written for #16 and #63 item 8 on the `mtp-verify` branch, and
`mtp-vx` merges it onto main. It has been checked on the CPU emulator only, never on a GPU.

- **The MTP layer** (model.layers.78): `ResidentGLM(mtp=True)`, with its own MLA cache, indexer and MoE.
  - `mtp_step` drafts one token from the token at position + 1 and the model's hidden state at position.
  - On device inputs (`rows_inputs`), a draft stays on the device (`token_next`) until the verify step reads it.
- **The verify step**: `forward_many` runs 1 to 8 tokens as one step, one graph a token count.
  - `many_linear='tokens'` runs the Linears a token at a time with the decode step's kernels. `many_linear='rows'`
    runs each in one launch for all the tokens, with the same bits:
    - `fp8_matvec_cvt_tiles_m4` runs the decode kernel for up to four tokens, each weight word loaded and decoded
      once for all of them; `fp8_matvec_cvt_tiles3_m4` does so for q_a, kv_a and the indexer's wk in one launch, as
      the decode step's `fp8_matvec_cvt_tiles3` does (alone, wk's and kv_a's few blocks leave most of the GPU idle);
    - a dense MLP's `fp8_moe_cvt_gate_up_rows` runs the decode kernel's blocks on every token's x; after the first
      token's blocks the weight comes from L2;
    - `bf16_matvec4_rows` (lm_head) reads each weight once for up to four tokens and sums each in `bf16_matvec4`'s
      order.
  - `many_attention='rows'` launches each attention kernel once for all the tokens, with the decode kernels' bits
    (the `*_rows_at` kernels).
  - `many_moe='grouped'` runs the routed experts as prefill's grouped block-FP8 GEMMs, so an expert is read once
    for every token that picked it.
    - Its inputs are e4m3, as SGLang's are, so its values are close to forward()'s but not equal.
    - With `many_moe='rows'` (a token at a time), a verify step is bit for bit forward().
- **The rounds**: `gpu/speculative.py`.
  - A round drafts K tokens, verifies them with the last token, and accepts drafts up to the first disagreement,
    plus the model's own token.
  - Rolling back only moves the position.
  - The accepted drafts' MTP rows are written again from the model's hidden states.
  - `PromptRows` runs the prompt's MTP rows with prefill's kernels (`mtp_prefill_chunk`).
- **Serving**: `ResidentGLM(mtp_drafts=K)` serves greedy requests this way. Under TP, rank 0 sends `V token
  budget` and each follower runs its own Speculator.

## The port to Vx, in steps

Each step is behind a flag and off by default. Each is checked as the rest of the Vx host is: `--dry-run`
against `record_launches.py` (every launch, buffer and weight byte, with no GPU), then on the GPU.

1. **`glm_decode --mtp K`**: greedy MTP decoding of one prompt at any TP size, with Python's served flow:
   - the prompt in chunks: `prefill_chunk`, its final hidden rows, then `mtp_prefill_chunk`;
   - the last prompt token as a decode step, its hidden state downloaded for the MTP layer;
   - then steps of up to K drafts (`mtp_step` with a device draft), one verify step (`forward_many(drafts=K)`) and
     the accepted drafts' MTP rows, each with what the request has left as its budget.

   It runs with `many_attention='rows'`, `many_linear='rows'` and `many_moe='grouped'`. `--mtp-linear tokens` and
   `--mtp-moe rows` select the other two. On one H200 (a 4-layer proxy), `many_linear='rows'` took the K=3 verify step
   from 3.19 to 2.26 ms; both give the decode step's bits.

   On the GPU, it needs no Python:
   - the tokens against plain greedy decoding, which differ only by the grouped experts' e4m3 rounding;
   - the accept length;
   - the verify step's time against a decode step's;
   - ms a token.

   **Target:** a 6-token verify step at about 1.3x a decode step, and drafts at about 0.3 ms.
2. **`glm-vx-serve --mtp K`**: the scheduler's speculative steps, and the followers' `F token 2` and `V token
   budget` commands (host/serve/README.md). On the CPU test model it gives the Python engine's frames and the plain
   greedy tokens. Its device calls are glm_decode's, checked with `--dry-run --generate N`.
3. **What the GPU numbers ask for**:
   - accepting on the device, so the next round's first draft launches before the host reads the verify step;
   - a rows kernel for the indexer's scores past `index_topk`, which still runs a token at a time.
