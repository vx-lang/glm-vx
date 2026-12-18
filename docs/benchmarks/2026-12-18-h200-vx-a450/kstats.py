"""Per-kernel launch times in an nsys trace (sqlite export, --trace=cuda --cuda-graph-trace=node): for each kernel whose
name matches PATTERN, the launches, the median and mean duration in us and the total in ms. One line a kernel.
Usage: python3 kstats.py TRACE.sqlite PATTERN"""
import re
import sqlite3
import sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1])
pat = re.compile(sys.argv[2])
names = dict(db.execute('select id, value from StringIds'))
by = defaultdict(list)
for s, e, n in db.execute('select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL'):
    name = names.get(n, str(n))
    if pat.search(name):
        by[name].append((e - s) / 1e3)
for name, ds in sorted(by.items(), key=lambda x: -sum(x[1])):
    ds.sort()
    print(f'{name[:60]:60s} n={len(ds):6d} median={ds[len(ds) // 2]:9.2f} us mean={sum(ds) / len(ds):9.2f} us '
          f'total={sum(ds) / 1e3:9.2f} ms')
