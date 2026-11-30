#!/usr/bin/env python3
"""Check host/build/glm_decode (#71, step 3) against gpu/resident.py.

--static (any machine, no GPU): glm_decode's dry run (--dry-run: launches-vx.txt, plan-vx.txt, rope-vx.bin) against
host/decode/record_launches.py's trace of ResidentGLM on the same checkpoint:
- every launch the same, in the same order: the kernel, grid, block, dynamic shared memory, and each argument
  (a scalar's value or float bits; a tensor's buffer, byte offset and the extents its descriptor gets);
- every buffer the steps use made with the same size;
- every first content the same bytes (sha256 of Python's upload);
- every weight the same bytes: each piece of the plan read from its shard (BF16 widened to f32) hashes to
  Python's upload at that offset;
- decode_inputs' table (cos, sin and the step buffer of each position) against Python's, element by element.

--gpu: host/decode/reference.py's outputs against glm_decode's on the same prompt: the same token at every step, and
the logits of every step bit-identical.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def canonical_python(trace, spawn_dir):
    """The trace's step events as glm_decode writes its log."""
    names = {a['id']: a['name'] for a in trace['allocations']}
    manifests = {}
    lines = []
    in_step = False
    for e in trace['events']:
        kind = e['event']
        if kind == 'step_begin':
            in_step = True
            lines.append(f"S step {e['position']}")
        elif kind == 'step_end':
            in_step = False
        elif not in_step:
            continue
        elif kind == 'upload' and names[e['tensor']['alloc']] == 'device.state':
            lines.append('U device.state')
        elif kind == 'download_async':
            lines.append('D device.state')
        elif kind == 'capture_begin':
            lines.append('C capture')
        elif kind == 'graph_launch':
            lines.append('G replay')
        elif kind == 'launch' and e['path'] == 'spawn':
            name = e['ptx'][:-len('.ptx')]
            if name not in manifests:
                manifests[name] = json.loads((spawn_dir / (name + '.json')).read_text())
            params = manifests[name]['params']
            grid = list(e['grid']) + [1] * (3 - len(e['grid']))
            words = []
            for p, a in zip(params, e['args']):
                if 'tensor' in a:
                    t = a['tensor']
                    dims = [int(np.prod(t['shape']))] if p.get('rank', 1) == 1 else t['shape']
                    words.append(f"{p['name']}={names[t['alloc']]}@{t['offset']}[{','.join(str(d) for d in dims)}]")
                elif 'f32' in a:
                    words.append(f"{p['name']}=f:{a['bits']}")
                else:
                    words.append(f"{p['name']}=i:{a[p['type']]}")
            lines.append(f"L {name} g{','.join(str(g) for g in grid)} b{e['block']} s{e['shared_bytes']} : " + ' '.join(words))
        elif kind == 'launch':
            words = []
            for a in e['args']:
                if 'tensor' in a:
                    t = a['tensor']
                    nbytes = int(np.prod(t['shape'])) * np.dtype(t['dtype']).itemsize
                    words.append(f"{names[t['alloc']]}@{t['offset']}+{nbytes}")
                elif 'f32' in a:
                    words.append(f"f:{a['f32']['bits']}")
                else:
                    words.append(f"i:{a['i32']}")
            lines.append(f"L {e['kernel']} g{e['grid'][0]},1,1 b{e['block'][0]} s0 : " + ' '.join(words))
    return lines


def python_rope_table(trace_checkpoint, layers, max_tokens):
    """decode_inputs' table as ResidentGLM._device_setup makes it."""
    sys.path.insert(0, str(ROOT))
    from kernels.backend import _make_rope_coefficients
    from gpu.tp_serve import load_model
    model = load_model(trace_checkpoint, layers)
    rot, theta, topk = model.rot, float(model.theta), model.index_topk
    rows = []
    for position in range(max_tokens):
        cosine, sine = _make_rope_coefficients(rot, float(position), theta)
        count = min(topk, position + 1)
        splits = min(64, max(1, (count + 31) // 32))
        rows.append(np.concatenate([cosine, sine, np.array([position, position + 1, count, splits], np.int32).view(np.float32)]))
    return np.ascontiguousarray(np.stack(rows), dtype=np.float32)


def static(args):
    trace = json.loads(Path(args.trace).read_text())
    dry = Path(args.dry)
    failures = []
    # Launches.
    want = canonical_python(trace, Path(args.spawn))
    got = [l for l in (dry / 'launches-vx.txt').read_text().splitlines() if l]
    launches = sum(1 for l in want if l.startswith('L '))
    if want == got:
        print(f'launches: the same {launches} launches and {len(want) - launches} other events, in order')
    else:
        for i, (w, g) in enumerate(zip(want, got)):
            if w != g:
                failures.append(f'launch line {i}:\n  python {w}\n  vx     {g}')
                break
        if len(want) != len(got):
            failures.append(f'launch lines: python {len(want)}, vx {len(got)}')
    # Buffers, fills and weights.
    allocations = {a['name']: a for a in trace['allocations']}
    used = set()
    for e in trace['events']:
        if e['event'] == 'launch':
            used.update(a['tensor']['alloc'] for a in e['args'] if 'tensor' in a)
        elif e['event'] in ('download_async',):
            used.add(e['tensor']['alloc'])
    used_names = {a['name'] for a in trace['allocations'] if a['id'] in used}
    plan = (dry / 'plan-vx.txt').read_text().splitlines()
    buffers, fills, pieces = {}, {}, []
    for line in plan:
        kind, rest = line.split(' ', 1)
        if kind == 'B':
            name, nbytes = rest.rsplit(' ', 1)
            buffers[name] = int(nbytes)
        elif kind == 'F':
            name, data = rest.rsplit(' ', 1)
            fills[name] = bytes.fromhex(data)
        elif kind == 'W':
            name, at, shard, start, nbytes, widen = rest.rsplit(' ', 5)
            pieces.append((name, int(at), shard, int(start), int(nbytes), widen == '1'))
    for name in sorted(used_names - set(buffers)):
        failures.append(f'buffer {name}: Python uses it, the engine has none')
    for name, nbytes in buffers.items():
        a = allocations.get(name)
        if a is None:
            failures.append(f'buffer {name}: Python has none')
        elif a['nbytes'] != nbytes:
            failures.append(f'buffer {name}: {nbytes} bytes, Python {a["nbytes"]}')
    print(f'buffers: {len(buffers)} in the engine, {len(used_names)} used by Python\'s steps')
    rope_name = 'device.positions'
    for name, data in fills.items():
        if name == rope_name:
            continue
        uploads = allocations[name]['uploads'] if name in allocations else []
        if [(0, len(data), hashlib.sha256(data).hexdigest())] != [tuple(u) for u in uploads]:
            failures.append(f'fill {name}: not Python\'s first contents')
    print(f'fills: {len(fills) - 1} first contents checked')
    # Python's first-content uploads that the engine lacks (a buffer Python fills, the engine leaves undefined).
    for name in sorted(used_names):
        a = allocations[name]
        if a['uploads'] and name not in fills and not name.startswith('w:') and name not in ('device.state',):
            failures.append(f'fill {name}: Python uploads first contents, the engine none')
    shards = {}
    expect = {}
    for name in buffers:
        if name.startswith('w:'):
            expect[name] = {(u[0], u[1]): u[2] for u in allocations[name]['uploads']} if name in allocations else {}
    checked = 0
    for name, at, shard, start, nbytes, widen in pieces:
        f = shards.get(shard)
        if f is None:
            f = shards[shard] = open(Path(args.checkpoint) / shard, 'rb')
        f.seek(start)
        raw = f.read(nbytes)
        data = ((np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).tobytes() if widen else raw)
        sha = hashlib.sha256(data).hexdigest()
        if expect.get(name, {}).get((at, len(data))) != sha:
            failures.append(f'weight {name} at {at}: not Python\'s bytes')
        checked += 1
    covered = {}
    for name, at, _s, _f, nbytes, widen in pieces:
        covered[name] = covered.get(name, 0) + nbytes * (2 if widen else 1)
    for name in buffers:
        if name.startswith('w:') and covered.get(name) != buffers[name]:
            failures.append(f'weight {name}: the pieces cover {covered.get(name)} of {buffers[name]} bytes')
    print(f'weights: {checked} pieces read from the shards and hashed, '
          f'{sum(v for v in covered.values()) / 2**30:.2f} GiB')
    # decode_inputs' table.
    mine = np.frombuffer((dry / 'rope-vx.bin').read_bytes(), np.uint32)
    theirs = python_rope_table(args.checkpoint, trace['layers'], trace['max_tokens']).view(np.uint32).reshape(-1)
    if fills.get(rope_name) != (dry / 'rope-vx.bin').read_bytes():
        failures.append('device.positions: the fill is not rope-vx.bin')
    py_sha = allocations[rope_name]['uploads'][0][2]
    if hashlib.sha256(theirs.tobytes()).hexdigest() != py_sha:
        failures.append("device.positions: this script's table is not ResidentGLM's")
    if mine.shape != theirs.shape:
        failures.append(f'device.positions: {mine.size} words, Python {theirs.size}')
    else:
        differ = np.flatnonzero(mine != theirs)
        width = 2 * (trace.get('rot', 64) // 2) + 4
        if differ.size:
            gap = np.abs(mine[differ].view(np.float32).astype(np.float64) - theirs[differ].view(np.float32))
            print(f'rope table: {differ.size} of {mine.size} words differ (the engine\'s powf, cos and sin are correctly '
                  f'rounded, numpy\'s float32 ones are not; at most {gap.max():.3g} apart), '
                  f'first at position {differ[0] // width}; the step buffers '
                  f'{"differ" if any(i % width >= width - 4 for i in differ) else "are the same"}')
            if any(i % width >= width - 4 for i in differ):
                failures.append('device.positions: a step buffer differs')
            (dry / 'rope-differ.txt').write_text(' '.join(str(int(i)) for i in differ[:1000]) + '\n')
        else:
            print('rope table: the same bits')
    for f in failures:
        print('FAILED ' + f)
    print('static: ' + ('ok' if not failures else 'FAILED'))
    return 1 if failures else 0


def gpu(args):
    vx, py = Path(args.vx), Path(args.py)
    failures = []
    tv = (vx / 'tokens-vx.txt').read_text().split('\n')
    tp = (py / 'tokens-py.txt').read_text().split('\n')
    tv = [l for l in tv if l]
    tp = [l for l in tp if l]
    if tv != tp:
        first = next((i for i, (a, b) in enumerate(zip(tv, tp)) if a != b), min(len(tv), len(tp)))
        failures.append(f'tokens: step {first} differs (vx {tv[first] if first < len(tv) else None!r}, '
                        f'python {tp[first] if first < len(tp) else None!r}); vx {len(tv)} steps, python {len(tp)}')
    else:
        print(f'tokens: the same {len(tv)} steps (position, input, chosen)')
    lv = np.frombuffer((vx / 'logits-vx.bin').read_bytes(), np.uint32)
    lp = np.frombuffer((py / 'logits-py.bin').read_bytes(), np.uint32)
    vocab = args.vocab
    if lv.size != lp.size or lv.size % vocab:
        failures.append(f'logits: vx {lv.size} words, python {lp.size}')
    else:
        steps = lv.size // vocab
        same = [bool(np.array_equal(lv[s * vocab:(s + 1) * vocab], lp[s * vocab:(s + 1) * vocab])) for s in range(steps)]
        if all(same):
            print(f'logits: {steps} steps of {vocab}, bit-identical')
        else:
            bad = [s for s, ok in enumerate(same) if not ok]
            a = lv[bad[0] * vocab:(bad[0] + 1) * vocab].view(np.float32)
            b = lp[bad[0] * vocab:(bad[0] + 1) * vocab].view(np.float32)
            failures.append(f'logits: {len(bad)} of {steps} steps differ, first {bad[0]} '
                            f'(max abs {float(np.max(np.abs(a.astype(np.float64) - b))):.3g})')
    if (py / 'rope-py.bin').exists() and args.rope:
        same = (py / 'rope-py.bin').read_bytes() == Path(args.rope).read_bytes()
        print(f'rope table: {"the same as" if same else "not"} ResidentGLM\'s')
    for f in failures:
        print('FAILED ' + f)
    print('gpu: ' + ('ok' if not failures else 'FAILED'))
    return 1 if failures else 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--static', action='store_true')
    p.add_argument('--trace', help='record_launches.py --out')
    p.add_argument('--dry', help="glm_decode --dry-run's OUT_DIR")
    p.add_argument('--checkpoint')
    p.add_argument('--spawn', default=str(ROOT / 'gpu' / 'build' / 'spawn'))
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--vx')
    p.add_argument('--py')
    p.add_argument('--rope', help="the table glm_decode used (its rope-vx.bin, or the --rope-table it was given)")
    p.add_argument('--vocab', type=int, default=154880)
    args = p.parse_args()
    if args.static:
        return static(args)
    if args.gpu:
        return gpu(args)
    p.error('pass --static or --gpu')


if __name__ == '__main__':
    sys.exit(main())
