#!/usr/bin/env python3
"""Live demo on one H200: time the MoE down kernel with an inline-PTX core against the plain-Vx one.

Runs docs/benchmarks/2026-11-20-h200-moe-down/moe_down_bench.py (one decode step's routed-expert down projection at
one TP8 rank's shapes, random FP8 weights, L2 flushed before each launch) and prints the two served candidates in a
few lines. Run from anywhere; the repo's gpu/build/spawn must hold the built kernels (gpu/spawn/moe_mma/build.sh and
copy.ptx for the L2 flush).

    python3 nvidia-social/moe_down_live.py              # on the H200, about 10-20 s
    python3 nvidia-social/moe_down_live.py --json R     # print a saved result (R from --save, or the bench's logs/)
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / 'docs' / 'benchmarks' / '2026-11-20-h200-moe-down' / 'moe_down_bench.py'


def show(r):
    us, rounds = r['us'], r['us_rounds']
    span = lambda n: f'[{min(rounds[n]):.2f}-{max(rounds[n]):.2f}]'
    n_rounds = len(rounds['mma16'])
    print(f"MoE down projection, one decode step on one TP8 rank: {r['rows']} rows x {r['cols']}, "
          f"{r['k']} experts, FP8 weights")
    print(f'GPU time on one H200, L2 flushed before each launch; median of {n_rounds} rounds [fastest-slowest]\n')
    print(f"  inline-PTX core  fp8_moe_mma16_down_at   {us['mma16']:6.2f} us  {span('mma16')}")
    print(f"  plain Vx         fp8_moe_vxmm16_down_at  {us['vxmm16']:6.2f} us  {span('vxmm16')}")
    ratio = us['vxmm16'] / us['mma16']
    print(f'\n  plain Vx / inline PTX = {ratio:.3f}  ({(1 - ratio) * 100:.1f}% less time)')
    ok = all(r['finite'][n] for n in ('mma16', 'vxmm16'))
    print(f"  outputs: {'all finite' if ok else 'NOT FINITE'}; the two kernels differ by "
          f"{r['vxmm16_vs_mma16']:.1e} of max |out|; each within "
          f"{max(r['vs_model']['mma16'], r['vs_model']['vxmm16']):.1e} of the f16 reference")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--ptx', type=Path, default=ROOT / 'gpu' / 'build' / 'spawn' / 'moe_mma')
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--repeats', type=int, default=50)
    p.add_argument('--json', type=Path, help='print this saved result instead of running')
    p.add_argument('--save', type=Path, help="also keep the bench's JSON here")
    a = p.parse_args()
    if a.json:
        show(json.loads(a.json.read_text()))
        return
    with tempfile.TemporaryDirectory() as d:
        out = a.save or Path(d) / 'moe_down.json'
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), os.environ.get('PYTHONPATH')])))
        run = subprocess.run([sys.executable, str(BENCH), '--ptx', str(a.ptx.resolve()), '--rounds', str(a.rounds),
                              '--repeats', str(a.repeats), '--output', str(out.resolve())],
                             cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if run.returncode:
            sys.exit(run.stderr.strip() or f'moe_down_bench.py exited with {run.returncode}')
        show(json.loads(out.read_text()))


if __name__ == '__main__':
    main()
