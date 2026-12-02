# GLM-5.3 on glm-vx-serve, measured as SemiAnalysis InferenceX measures (#80), and Vx #4443's GPU check

This ran on 2026-12-02, 03:00-04:37Z, on one Nebius 8x H200 node in eu-west1:
- gpu-h200-sxm, 8gpu-128vcpu-1600gb, preemptible;
- driver 580.196.07, CUDA 13.0, every GPU pair NV18.

GLM-5.3 (`zai-org/GLM-5.3`, block FP8, 756 GB) was downloaded on the node. glm-vx was main cabed44, built with Vx
8b955de6e. The node was preempted at 04:37:36Z, during the 32k run; everything before it finished.

## What ran

- **The model.** `dl.sh` downloaded it over plain HTTP in 2128 s. `verify_dl.py` then checked all 156 files'
  sizes against the Hub's.
- **The job.** `go.sh` set the node up and started `builds.sh`, `j4443.sh` and `jinfx.sh`. Each is resumable, and each
  writes one line of its log a result (`jinfx.log`, `j4443.log`, `builds.log`, `dl.log`).
- **The Python engine** (`server.py --backend vx-gpu-resident --front`, the README's options) answered
  `host/serve/compare_serve.py`'s 10 requests:
  - prompts: short.txt (16 tokens) and long.txt (2,100);
  - each one greedy, streamed, and 3 sampled;
  - 32 tokens each.

  Its replies are in `bench-out/cmp-py/`.
- **glm-vx-serve** (the README's command, with `--max-context 65536 --token-budget 66560`) answered the same 10
  requests. Its replies are in `bench-out/cmp-vx/`, compared by `cmp_offline.py`.
- **InferenceX's client** then ran against glm-vx-serve:
  - the client: `inferencex-e2e/infx/bench_serving` at InferenceX b4e8310398f2, `--backend vllm`;
  - their fixed-sequence method (`infx/bench/fixed_seq.py`): random prompts with `--random-range-ratio 0.8`,
    `--request-rate inf`, `--ignore-eos`, 10x the concurrency in prompts and 2x in warm-ups;
  - the numbers from each result JSON as `infx/results/fixed_sequence.py` derives them (`infx_summary.py`):
    tok/s/GPU is total tokens/s / 8, and tok/s/user is 1000 / TPOT (ms).

**One change to their client** (`infx-client.patch`). It leaves out the `"logprobs": null` it always sends, because
glm-vx's front end refuses fields it does not take (#84). The request means the same thing.

## Results

**Correctness:** glm-vx-serve's 10 replies are the same tokens as the Python engine's (`B-same-as-python`). This is
the first check of the Vx host on GLM-5.3 itself; before, it had run only on the 4-layer proxy.

| workload | concurrency | prompts | tok/s/GPU | tok/s/user, median | TTFT median | request median |
|---|---|---|---|---|---|---|
| 1k/1k | 1 | 10/10 | 29.9 | 124.1 | 0.25 s | 7.5 s |
| 8k/1k | 1 | 10/10 | 58.5 | 112.5 | 9.4 s | 17.8 s |
| 8k/1k | 4 | 40/40 | 58.9 | 112.6 | 61.7 s | 69.8 s |

(`bench-out/infx/B-*.json`, `jinfx.log`.)
- glm-vx-serve decodes one sequence at a time (`bench-out/B-health.json`: `max_sequences` 1, `batched_prefill`
  false). So at concurrency 4 tok/s/GPU and tok/s/user stay the same, and only the wait before the first token
  grows.
- An 8k prompt's prefill takes 9.4 s, about 780 tokens/s, more than half of each 8k/1k request. Past `index_topk`
  (2,048) the attention is `mha_prefill_sparse`, float32 on the CUDA cores (#81).

For reference, InferenceX's page for GLM-5 on H200 (SGLang FP8, 8k/1k single-turn, data 2026-03-19 to 05-19) lists
788 / 572 / 395 tok/s/GPU at 30 / 50 / 75 tok/s/user. It lists no point at 100 or above. The page carries an
"Unofficial Deployment ... may be modified or out of date" banner.

**Not run:** 32k/1k (interrupted by the preemption), GSM8K, and ~64k/1k (63,488 in, the most `--max-context 65536`
allows).

## Vx #4443 on the same node (`j4443.sh`, `j4443.log`, `w4443/`)

Vx #4443 (c35ad8ef9, Vx main) makes the first use of a declared GPU choose that GPU for the process. `j4443.sh`
built a toolchain bundle from c35ad8ef9 on the node. With it, and with 8b955de6e as the control, it built
`host/gpu_sys_check` and ran `host/check_gpu_sys.py --device N`, as `evidence/h200-20261201-engine` did for #4426.

| run | vxc | device | result |
|---|---|---|---|
| ctl-d1 | 8b955de6e | 1 | stops: `[Vx CUDA] FATAL: launching vx_npu_kernel_1 (from glm_vx_spawn_scale ...) failed: CUDA_ERROR_INVALID_HANDLE` (#4424) |
| fix-d1 | c35ad8ef9 | 1 | direct: ok, a graph of 3 nodes |
| fix-d7 | c35ad8ef9 | 7 | direct: ok, a graph of 3 nodes |
| fix-d0-all | c35ad8ef9 | 0 | all six modes ok: direct, lifetimes, mixed-view, fp8-gemm, peer (NCCL), bf16-matmul (cuBLASLt) |

`static-fix` is ok, and `ldd-fix.txt` shows c35ad8ef9's libraries in the binary. The other runs' "0 distinct kernel
images" failure is the static check reading the wrapper script that clears `LD_LIBRARY_PATH`, not the binary (as
for #4426).

## Cost

`guard.sh` stopped the node at a spend cap and checked the spot price every 2 minutes. The node was billed about
97 minutes at $0.79/GPU-h. About 34 minutes of that was idle: the node started while the job was waiting for
approval.
