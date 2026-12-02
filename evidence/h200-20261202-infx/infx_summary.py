"""One line from an InferenceX client result (--save-result JSON): InferenceX's derived numbers as
infx/results/fixed_sequence.py computes them: tput_per_gpu = total_token_throughput / GPUs, interactivity = 1000 / TPOT
(ms), latencies in seconds.

    infx_summary.py RESULT.json [GPUS]
"""
import json
import sys

r = json.load(open(sys.argv[1]))
gpus = int(sys.argv[2]) if len(sys.argv) > 2 else 8


def f(v):
    return f'{v:.4g}'


def intvty(key):
    v = r.get(key) or 0
    return f(1000 / v) if v > 0 else '-'


print(f"completed {r['completed']}/{r['num_prompts']} in {r['duration']:.0f}s; "
      f"tput/GPU {f(r['total_token_throughput'] / gpus)} (output {f(r['output_throughput'] / gpus)}); "
      f"intvty median {intvty('median_tpot_ms')} p90 {intvty('p90_tpot_ms')} tok/s/user; "
      f"TTFT median {f(r['median_ttft_ms'] / 1000)} p90 {f(r['p90_ttft_ms'] / 1000)} s; "
      f"E2EL median {f(r['median_e2el_ms'] / 1000)} s; in {r['total_input_tokens']} out {r['total_output_tokens']} tokens")
