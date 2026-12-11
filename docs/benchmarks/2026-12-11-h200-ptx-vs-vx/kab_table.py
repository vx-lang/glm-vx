"""The kernel-by-kernel table of jkab.sh's runs: for each kernel that had hand-written PTX, its median time as the
PTX version (build allptx), as on main, and as the Vx version (build allvx), in the runs that launch it; the
ratio Vx / PTX; and the noise floor from every kernel that is the same PTX in all three builds.
Usage: python3 kab_table.py OUT_DIR (jkab.sh's out/, with TYPE-BUILD-REP/kstats.txt)"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
BUILDS = ('allptx', 'main', 'allvx')
TYPES = ('d8f16', 'd8vx16', 'd30f16', 'b16', 'mtp3')
LINE = re.compile(r'^(\S+)\s+n=\s*(\d+) median=\s*([\d.]+) us mean=\s*([\d.]+) us total=\s*([\d.]+) ms')

# stats[type][build][rep][kernel] = (n, median us, total ms)
stats = defaultdict(lambda: defaultdict(dict))
for d in sorted(out.iterdir()):
    k = d / 'kstats.txt'
    if not d.is_dir() or not k.exists():
        continue
    ty, b, rep = d.name.rsplit('-', 2)
    rows = {}
    for line in k.read_text().splitlines():
        m = LINE.match(line)
        if m:
            rows[m[1]] = (int(m[2]), float(m[3]), float(m[5]))
    stats[ty][b][rep] = rows


def med(ty, b, kernel):
    """The kernel's median launch time in a run type and build: the median over the reps' medians, and its
    launches a run (None if not launched)."""
    v = [r[kernel] for r in stats[ty][b].values() if kernel in r]
    if not v:
        return None, 0
    return statistics.median(x[1] for x in v), v[0][0]


# (kernel, what had PTX, run types to read it in)
PAIRS = [
    ('glm_vx_spawn_index_scores_mma_hist_at', 'decode: indexer scores + top-k bins (warp body; %laneid)', ('d8f16', 'd30f16')),
    ('glm_vx_spawn_index_q_bf16_at', 'prefill: indexer q to bf16 (one load + convert)', ('d8f16', 'd30f16')),
    ('glm_vx_spawn_index_scores_chunk_at', "prefill: a chunk's indexer scores (warp body, copy, %laneid)", ('d8f16', 'd30f16')),
    ('glm_vx_fp8_gemm_grouped_m64', 'prefill: routed experts FP8 GEMM (TMA/mbarrier helpers, wgmma)', ('d8f16', 'd30f16')),
    ('glm_vx_fp8_gemm_grouped_loop_m64', 'batched decode: routed experts FP8 GEMM (same helpers)', ('b16',)),
    ('glm_vx_fp8_gemm_reduce', 'split-K reduce (bf16 convert)', ('d8f16', 'd30f16', 'b16', 'mtp3')),
    ('glm_vx_spawn_index_scores_mma_hist_slots_at', 'batched decode: indexer scores (warp body)', ('b16',)),
    ('glm_vx_spawn_index_scores_mma_hist_rows_at', 'MTP verify: indexer scores (warp body)', ('mtp3',)),
    ('glm_vx_spawn_fp8_moe_vxmm16_down_at', 'decode --moe-mma vx16: MoE down, routing helper', ('d8vx16',)),
]

print('## Each kernel as its hand-written PTX version and as its Vx version\n')
print('Median launch time in µs (the median of the two runs\' medians); the ratio is Vx / PTX (below 1: Vx faster).\n')
print('| Kernel | What had PTX | Run | Launches a run | PTX (allptx) | main | Vx (allvx) | Vx / PTX | main / PTX |')
print('|---|---|---|---|---|---|---|---|---|')
for kernel, what, types in PAIRS:
    for ty in types:
        p, n = med(ty, 'allptx', kernel)
        m, _ = med(ty, 'main', kernel)
        v, _ = med(ty, 'allvx', kernel)
        if p is None:
            continue
        r = f'{v / p:.3f}' if v else '—'
        rm = f'{m / p:.3f}' if m else '—'
        print(f'| `{kernel.replace("glm_vx_spawn_", "").replace("glm_vx_", "")}` | {what} | {ty} | {n} | {p:.2f} | '
              f'{m:.2f} | {v:.2f} | **{r}** | {rm} |')

print('\n## The MoE down projection: inline-PTX kernel against plain-Vx kernel (in the decode step)\n')
a, n = med('d8f16', 'main', 'glm_vx_spawn_fp8_moe_mma16_down_at')
for b in BUILDS:
    v, nv = med('d8vx16', b, 'glm_vx_spawn_fp8_moe_vxmm16_down_at')
    p, _ = med('d8f16', b, 'glm_vx_spawn_fp8_moe_mma16_down_at')
    if p and v:
        print(f'- build {b}: fp8_moe_mma16_down_at {p:.2f} µs ({n} launches), fp8_moe_vxmm16_down_at {v:.2f} µs; '
              f'ratio {v / p:.3f}')

print('\n## Noise floor: kernels that are the same PTX in all three builds\n')
changed = {k for k, _, _ in PAIRS} | {'glm_vx_spawn_fp8_moe_mma16_down_at', 'glm_vx_fp8_gemm_m64'}
for ty in TYPES:
    devs = []
    for kernel in set().union(*(r.keys() for b in BUILDS for r in stats[ty][b].values())) - changed:
        vals = [med(ty, b, kernel) for b in BUILDS]
        if any(x[0] is None for x in vals) or vals[0][1] < 20 or vals[0][0] < 2.0:
            continue
        ms = [x[0] for x in vals]
        devs.append((max(ms) / min(ms) - 1, kernel, ms))
    if devs:
        devs.sort()
        q = devs[len(devs) // 2][0]
        worst = devs[-1]
        print(f'- {ty}: {len(devs)} kernels (≥ 20 launches, ≥ 2 µs): median spread {q * 100:.2f}%, largest '
              f'{worst[0] * 100:.2f}% ({worst[1]}: ' + ', '.join(f'{x:.2f}' for x in worst[2]) + ' µs)')

print('\n## Whole runs: the sum of all kernel time (ms), each build\n')
for ty in TYPES:
    cells = []
    for b in BUILDS:
        tot = [sum(x[2] for x in r.values()) for r in stats[ty][b].values()]
        cells.append(f'{b} ' + '/'.join(f'{t:.1f}' for t in tot) if tot else f'{b} —')
    print(f'- {ty}: ' + '; '.join(cells))
