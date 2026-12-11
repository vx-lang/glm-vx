"""The tables of this benchmark from ours.py's and sglang_side.py's runs: GPU time a call (µs) for each op, M and
implementation, the ratio of glm-vx's best to SGLang's best, and each output's error against cases.py's float64
reference (largest |error| over the largest |reference|, and the RMS error over the RMS reference).

    python3 compare.py DATA OUT    # OUT holds ours.json, sglang.json and the saved outputs; prints Markdown"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases  # noqa: E402

data, out = Path(sys.argv[1]), Path(sys.argv[2])
runs = {s: json.loads((out / f'{s}.json').read_text()) for s in ('ours', 'sglang') if (out / f'{s}.json').exists()}
t = defaultdict(dict)  # t[(op, M)][column] = us; a dense op's glm-vx kernels (tiles, tiles_m4, ...) share one column
kernel = {}  # (op, M, column): the implementation whose outputs were saved
for r in runs.values():
    for x in r['results']:
        col = 'glm-vx' if x['op'] != 'moe' and x['impl'].startswith('glm-vx') else x['impl']
        t[(x['op'], x['M'])][col] = x['us']
        kernel[(x['op'], x['M'], col)] = x['impl']
refs = {op: np.load(data / f'ref-{op}.npy') for op in ['moe', *cases.DENSE] if (data / f'ref-{op}.npy').exists()}


def err(side, op, impl, m):
    f = out / f'{side}-{op}-{impl.split()[-1]}-M{m}.npy'
    if not f.exists() or op not in refs:
        return None
    y, ref = np.load(f).astype(np.float64).reshape(m, -1), refs[op][:m]
    if not np.isfinite(y).all():
        return 'not finite'
    e = y - ref
    return f'{np.abs(e).max() / np.abs(ref).max():.1e} / {np.sqrt((e ** 2).mean() / (ref ** 2).mean()):.1e}'


s = runs.get('sglang', {})
print(f"GPU: {runs.get('ours', s).get('gpu')}; SGLang {s.get('sglang')}, torch {s.get('torch')}, Triton {s.get('triton')}, "
      f"CUDA {s.get('cuda')}, DeepGEMM {'on' if s.get('deepgemm') else 'off'}; L2 flush: "
      f"{', '.join(f'{k} {r.get(chr(102) + "lush", "copy")}' for k, r in runs.items())}")
for err_ in s.get('errors', []):
    print(f"- SGLang failed: {err_['op']} {err_['impl']} M={err_['M']}: {err_['error'][:200]}")
for op in ['moe', *cases.DENSE]:
    impls = sorted({i for (o, _), v in t.items() if o == op for i in v}, key=lambda i: (not i.startswith('glm-vx'), i))
    if not impls:
        continue
    ms = sorted(m for (o, m) in t if o == op)
    print(f'\n### {op}\n')
    print('| M | ' + ' | '.join(impls) + ' | glm-vx best / SGLang best |')
    print('|---|' + '---|' * (len(impls) + 1))
    for m in ms:
        v = t[(op, m)]
        ours = [v[i] for i in impls if i.startswith('glm-vx') and i in v]
        theirs = [v[i] for i in impls if i.startswith('sglang') and i in v]
        ratio = f'**{min(ours) / min(theirs):.2f}**' if ours and theirs else '—'
        print(f'| {m} | ' + ' | '.join(f'{v[i]:.2f}' if i in v else '—' for i in impls) + f' | {ratio} |')
    print('\nError against the float64 reference (max / RMS, relative):\n')
    print('| M | ' + ' | '.join(impls) + ' |')
    print('|---|' + '---|' * len(impls))
    for m in ms:
        print(f'| {m} | ' + ' | '.join(str(err('ours' if i.startswith('glm-vx') else 'sglang', op, kernel.get((op, m, i), i), m) or '—')
                                       for i in impls) + ' |')
