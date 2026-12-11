"""Each op's kernels, one graph replay at a time, from an nsys trace of ours.py or sglang_side.py run with --rounds 1
(nsys profile --trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi, exported to sqlite).

The timed loop runs each op --repeats times in the run's JSON order, each replay after an L2 flush kernel; so the
kernels between two flushes are one replay and the replays come in blocks of --repeats an op. For each op: the
median span of a replay (its first kernel's start to its last kernel's end, which is what the events time but for
the graph launch), and for each kernel of the replay, the median start (from the replay's first start) and
duration. Under programmatic dependent launch (SGLang's kernels use it on sm90) a kernel may start before the one
before it ends and wait for it, so its duration includes that wait: read the starts, not the sum of durations.

    python3 timeline.py TRACE.sqlite RUN.json"""
import json
import sqlite3
import statistics
import sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1])
run = json.loads(open(sys.argv[2]).read())
names = dict(db.execute('select id, value from StringIds'))
rows = [(s, e, names.get(n, str(n)), g) for s, e, n, g in
        db.execute('select start, end, shortName, gridX from CUPTI_ACTIVITY_KIND_KERNEL order by start')]
flush = lambda name, grid: name == 'reduce_kernel' or (name.endswith('fp8_matvec_cvt_tiles') and grid >= 4096) \
    or name.endswith('_copy') or name == 'glm_vx_spawn_copy'
replays, cur = [], []
for s, e, name, grid in rows:
    if flush(name, grid):
        if cur:
            replays.append(cur)
        cur = []
    else:
        cur.append((s, e, name))
if cur:
    replays.append(cur)
ops, rep = run['results'], run['repeats']
if len(replays) != len(ops) * rep:
    print(f'warning: {len(replays)} replays for {len(ops)} ops x {rep} repeats')
for i, op in enumerate(ops):
    block = replays[i * rep:(i + 1) * rep]
    if not block:
        break
    span = statistics.median((r[-1][1] - r[0][0]) / 1e3 for r in block)
    print(f"\n{op['op']} {op['impl']} M={op['M']}: replay span {span:.2f} us (events: {op['us']:.2f} us)")
    pos = defaultdict(list)
    for r in block:
        for j, (s, e, name) in enumerate(r):
            pos[(j, name)].append(((s - r[0][0]) / 1e3, (e - s) / 1e3))
    for (j, name), v in sorted(pos.items()):
        print(f'  {j:2d} {name[:58]:58s} start {statistics.median(x[0] for x in v):7.2f}  '
              f'duration {statistics.median(x[1] for x in v):7.2f} us  (n={len(v)})')
