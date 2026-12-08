# Iterating on one GPU, measuring on eight

Kernel and host work for GLM-5.3 is iterated on **one GPU at one tensor-parallel rank's shapes**, and every number we
report comes from an **end-to-end run on the 8 GPUs**. The one-GPU run says where the time goes and whether a change
moves it; it never stands in for TTFT or TPOT.

## validation/rank_profile.py

Rank 0 of 8 of GLM-5.3 (gpu/tp.ShardedModel) on one GPU, 4 layers deep by default (layers 0-2 dense with full
indexers, layer 3 MoE with a shared indexer), random weights in the checkpoint's formats, the served options
(`SERVED` in the script, `--options` JSON over them). It times:

- **W1 prefill**: a 1000-token prompt, then one call with CUDA events around each layer's attention and FFN (GPU ms,
  host enqueue ms, launches by kernel and cuBLASLt shape), and a cProfile of the host;
- **W3-like prefill**: a 2048-token chunk past index_topk (`--long 2048`, more positions comma separated);
- **decode**: `--decode` steps after the W1 prompt, as tp_real times them;
- **verify**: MTP's verify step, forward_many of each `--verify` token count (1-8) after the decode steps, against a
  decode step. `--options '{"many_moe": "grouped"}'` against the default is the A/B for the routed experts read once
  for all the step's tokens; `--nsys-verify N` profiles one replay of an N-token step.

`summary.txt` estimates all 78 layers from the 4 (3 dense, 18 MoE with a full indexer, 57 MoE with a shared one) and
the NCCL time of the all-reduces it skipped. Each case's last logits are saved for comparisons.

```sh
cd <a built checkout>   # gpu/build.sh, gpu/spawn/build.sh, gpu/spawn/fp8_gemm/build.sh
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 python validation/rank_profile.py --output run/a
python validation/rank_profile.py --compare run/a run/b             # per-part GPU ms, estimates, logits drift
validation/rank_profile_ab.sh ../main ../branch run/ab 3            # two builds, alternating rounds, then compare
```

A run takes about 10 minutes on an H200, most of it building the random model. z62 (2026-11-21) is the example: it
found the router's and the indexer's BF16 projections on the CUDA cores and a token at a time, predicted W1's GPU
time going from 507 to 272 ms across 78 layers, and the 8-GPU run then measured W1's TTFT going from 626 to 367 ms.

## Its limits

- **Not a step time or a TTFT.** No NCCL (the sums are no-ops, their time estimated), no server, no scheduler, no
  HTTP; 4 layers extrapolated, not 78 run.
- **Random weights exaggerate some sensitivities.** Near-uniform indexer scores put many keys at the top-k cutoff, so a
  small change in the indexer's inputs moves a W3-like chunk's logits far more than the real checkpoint's (z62: 21% of
  the largest logit). Check numerics that matter on the real model (tp_real's greedy tokens, GSM8K, a long-context
  check such as passkey retrieval past 2048 tokens).
- **One process, one GPU.** Alternate builds (rank_profile_ab.sh does) and keep every round; the GPU must be idle.

## The other one-GPU tools

| tool | what it answers |
|---|---|
| `validation/layer_profile.py` | each kernel of one decode layer under Nsight Compute: GPU time, DRAM bytes, share of peak |
| `validation/step_profile.py` | one warm decode step under graph replay, for nsys's kernel durations (full width, TP1) |
| `validation/moe_profile.py`, `validation/mla_profile.py` | the MoE expert and MLA decode kernels alone, at GLM-5.3's shapes |
| `validation/moe_mma_check.py`, `validation/topk_hist_ab.py` | one kernel family's values and times against a NumPy model or another build |

## Then on eight GPUs

`validation/tp_real.py` (the real checkpoint split over 8 GPUs: greedy tokens, step times) and the served runs of
docs/TP-SERVING-PLAN.md (`glm_vx.server --tp 8` through SGLang's `sglang.benchmark.serving`: W1, ShareGPT, W3,
GSM8K), alternating with what they are compared against, as docs/benchmarks' folders record them.
