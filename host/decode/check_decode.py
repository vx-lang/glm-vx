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
- decode_inputs' table (cos, sin and the step buffer of each position) against Python's, element by element;
- the kernels the engine calls directly (host/build/decode_kernels/direct.txt): each one's code in the program
  (--binary) does gpu/spawn/build_kernel.sh's floating-point arithmetic, in order, and has no `.maxnreg` (a direct call
  cannot carry a register budget); see direct_checks for why not the same PTX. And in each of their launches no
  tensor the kernel writes overlaps another of its tensors, as gpu_sys's Views refuses on the GPU.

--gpu: host/decode/reference.py's outputs against glm_decode's on the same prompt: the same token at every step, and
the logits of every step bit-identical. With --ranks N (reference.py --ranks N, host/decode/ranks.sh N): every rank's
tokens the same as Python's, and rank 0's vocabulary rows of the logits bit-identical (rank 0's are a sum of every
rank's partials from the first layer on).
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _place(names, t):
    """A recorded tensor as glm_decode logs a whole-buffer operand: name@offset+bytes."""
    return f"{names[t['alloc']]}@{t['offset']}+{int(np.prod(t['shape'])) * np.dtype(t['dtype']).itemsize}"


# cuBLASLt operands in the order glm_decode logs them.
_MATMUL_OPERANDS = {'fp8_block': ('out', 'x_codes', 'x_scales', 'w_codes', 'w_scales'), 'bf16': ('out', 'x', 'w')}


def canonical_python(trace, spawn_dir, uploads=None):
    """The trace's step and prefill-chunk events as glm_decode writes its log. A chunk's uploads (not the weights',
    which the plan checks) are `U name@offset+bytes` lines; their sha256s go to `uploads`, in order, except a tensor
    map's (recorded as zeros), whose line ends in `maps`."""
    names = {a['id']: a['name'] for a in trace['allocations']}
    manifests = {}
    lines = []
    in_step = in_chunk = False
    for e in trace['events']:
        kind = e['event']
        if kind == 'step_begin':
            in_step = True
            lines.append(f"S step {e['position']}")
        elif kind == 'step_end':
            in_step = False
        elif kind == 'chunk_begin':
            in_step = in_chunk = True
            lines.append(f"P chunk {e['start']} {e['count']}")
        elif kind == 'chunk_end':
            in_step = in_chunk = False
        elif kind == 'phase_begin':  # record_launches --mtp: the last prompt token, then each round; uploads listed
            in_step = in_chunk = True
            lines.append(f"R {e['label']}")
        elif kind == 'phase_end':
            in_step = in_chunk = False
        elif not in_step:
            continue
        elif kind == 'matmul':
            if e['type'] == 'fp8_block' and e['layout'] != {'out_dtype': 'float32', 'orientation': 'weights_a'}:
                lines.append(f"M unexpected layout {e['layout']}")
                continue
            strided = ''
            if e['type'] == 'bf16' and e['layout']:  # Bf16Matmul's batch and strides, as glm_decode logs them
                lay = dict(batch=1, x_ld=e['k'], w_ld=e['k'], out_ld=e['n'], x_stride=0, w_stride=0, out_stride=0)
                if set(e['layout']) - set(lay):
                    lines.append(f"M unexpected layout {e['layout']}")
                    continue
                lay.update(e['layout'])
                strided = (f" b{lay['batch']} ld {lay['x_ld']},{lay['w_ld']},{lay['out_ld']}"
                           f" st {lay['x_stride']},{lay['w_stride']},{lay['out_stride']}")
            words = [f"ws={_place(names, e['workspace'])}"]
            words += [f"{op}={_place(names, e['operands'][op])}" for op in _MATMUL_OPERANDS[e['type']]]
            lines.append(f"M {'fp8' if e['type'] == 'fp8_block' else 'bf16'} m{e['m']} n{e['n']} k{e['k']}{strided} : "
                         + ' '.join(words))
        elif kind == 'tensor_map':
            if (e['data_type'], e['swizzle'], e['l2_promotion']) != (0, '128B', '256B'):
                lines.append(f"T unexpected map {e}")
                continue
            lines.append(f"T {names[e['alloc']]}@{e['offset']} {e['rows']}x{e['cols']} s{e['row_stride']} "
                         f"b{e['box_rows']}x{e['box_cols']} e{e['element_bytes']}")
        elif kind == 'upload' and in_chunk and not names[e['tensor']['alloc']].startswith(('w:', 'device.')):
            name = names[e['tensor']['alloc']]
            if name.startswith('_grouped.maps['):
                lines.append(f"U {_place(names, e['tensor'])} maps")
            else:
                lines.append(f"U {_place(names, e['tensor'])}")
                if uploads is not None:
                    uploads.append(e['sha256'])
        elif kind == 'upload' and names[e['tensor']['alloc']] == 'device.state':
            lines.append('U device.state')
        elif kind == 'download_async':
            lines.append('D device.state')
        elif kind == 'collective':
            lines.append(f"N {e['op']} in={_place(names, e['input'])} out={_place(names, e['output'])}")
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


def entries(ptx):
    """Each `.visible .entry NAME(...) { ... }` of a PTX text, by name (host/check_gpu_sys.py's)."""
    found = {}
    for m in re.finditer(r'^\.visible \.entry (\w+)\(', ptx, re.M):
        depth, j = 0, ptx.index('{', m.end())
        for j in range(j, len(ptx)):
            depth += {'{': 1, '}': -1}.get(ptx[j], 0)
            if depth == 0:
                break
        found[m[1]] = ptx[m.start():j + 1]
    return found


def normalized(body, name):
    """An entry without its name, label numbers and `.maxnreg` line (spawn.awk's same_kernel, per entry)."""
    body = re.sub(rf'\b{name}(?=\b|_param)', 'K', body)
    body = re.sub(r'\$L__BB\d+_', '$L__BB_', body)
    return re.sub(r'^\.maxnreg \d+\n', '', body, flags=re.M)


ELEMENT_BYTES = {'f32': 4, 'i32': 4, 'u32': 4, 'u16': 2, 'bf16': 2, 'f16': 2, 'u8': 1, 'i64': 8}
# Floating-point arithmetic and conversions, not comparisons (a comparison and its branch can be written either way:
# `setp.leu` and a branch, or `setp.gt` and the branch the other way).
FP_ARITH = re.compile(r'^(?:@!?%\w+\s+)?((?:fma|add|sub|mul|div|rcp|sqrt|rsqrt|ex2|lg2|sin|cos|max|min|abs|neg|cvt|copysign|'
                      r'tanh)[.\w]*\.(?:f16x2|bf16x2|f16|bf16|f32|f64|e4m3x2|e5m2x2)\b[.\w]*)')


def fp_arith(body):
    return [m[1] for line in body.splitlines() if (m := FP_ARITH.match(line.strip()))]


def param_list(body, name):
    """An entry's .param lines, its name taken out, and without the `.global` a program's image puts on its pointers."""
    head = body[:body.index(')')]
    return [re.sub(r'\s+', ' ', l.replace(' .global', '')).strip() for l in normalized(head, name).splitlines()
            if '.param' in l]


def sm90_text(ptx_text, entry, ptxas):
    """The machine code ptxas gives for `entry` on sm_90 (its cubin's .text.<entry> section)."""
    import struct, subprocess, tempfile
    with tempfile.TemporaryDirectory() as t:
        Path(t, 'k.ptx').write_text(ptx_text)
        subprocess.run([ptxas, '-arch=sm_90', '-o', str(Path(t, 'k.cubin')), str(Path(t, 'k.ptx'))], check=True,
                       capture_output=True)
        b = Path(t, 'k.cubin').read_bytes()
    shoff, = struct.unpack_from('<Q', b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', b, 0x3a)
    secs = [struct.unpack_from('<IIQQQQIIQQ', b, shoff + i * shentsize) for i in range(shnum)]
    base = secs[shstrndx][4]
    for sec in secs:
        o = base + sec[0]
        if b[o:b.index(b'\0', o)].decode() == f'.text.{entry}':
            return b[sec[4]:sec[4] + sec[5]]
    return None


def direct_checks(args, launch_lines, failures):
    """The direct kernels' code in the program, and their launches' written ranges.

    A program's kernel images come from vxc compiling the whole program, and glm_decode is compiled on vxc's AST path,
    not the flat one build_kernel.sh's --emit-ptx and host/build.sh's check program take: its kernels' pointers are `.global`
    with no cvta, and some predicates and branches are written the other way. So each direct kernel is found by its
    parameters, and must have build_kernel.sh's floating-point arithmetic and conversions, in the same order, and no
    .maxnreg. With ptxas (PTXAS, or CUDA's), the report says which also give build_kernel.sh's sm_90 machine code. The GPU
    check (--gpu) is the comparison of the bits."""
    names = [l for l in Path(args.direct).read_text().split() if l]
    spawn = Path(args.spawn)
    images = [i.decode() for i in re.findall(rb'image=(.*?)\x00', Path(args.binary).read_bytes(), re.S)]
    carried, whole = {}, {}
    for image in images:
        for k, body in entries(image).items():
            carried[k], whole[k] = body, image
    ptxas = os.environ.get('PTXAS') or ('/usr/local/cuda/bin/ptxas' if Path('/usr/local/cuda/bin/ptxas').exists() else None)
    manifests = {}
    before = len(failures)
    exact = same_code = 0
    for name in names:
        m = manifests[name] = json.loads((spawn / f'{name}.json').read_text())
        if m.get('maxnreg') is not None:
            failures.append(f'{name}: a direct kernel with a register budget ({m["maxnreg"]})')
        ptx = (spawn / f'{name}.ptx').read_text()
        want = entries(ptx)[m['entry']]
        mine = [k for k, body in carried.items() if param_list(body, k) == param_list(want, m['entry'])]
        if len(mine) > 1:
            mine = [k for k in mine if fp_arith(carried[k]) == fp_arith(want)]
        if len(mine) != 1:
            failures.append(f'{name}: {len(mine)} of the program\'s {len(carried)} kernels take its parameters')
            continue
        k = mine[0]
        if fp_arith(carried[k]) != fp_arith(want):
            failures.append(f'{name}: the program\'s kernel ({k}) does other floating-point arithmetic than build_kernel.sh\'s')
        if '.maxnreg' in carried[k]:
            failures.append(f'{name}: the direct call\'s kernel has a .maxnreg')
        if normalized(carried[k], k) == normalized(want, m['entry']):
            exact += 1
        if ptxas and sm90_text(whole[k], k, ptxas) == sm90_text(ptx, m['entry'], ptxas):
            same_code += 1
    if len(failures) == before:
        print(f'direct calls: {len(names)} kernels, each with build_kernel.sh\'s floating-point arithmetic in order and no '
              f'.maxnreg; {exact} the same PTX'
              + (f', {same_code} the same sm_90 machine code ({Path(ptxas).name})' if ptxas else ''))
    # In each launch of a direct kernel, no written tensor overlaps another tensor of the launch.
    launches = 0
    before = len(failures)
    for line in launch_lines:
        parts = line.split(' ')
        if parts[0] != 'L' or parts[1] not in manifests:
            continue
        launches += 1
        params = {p['name']: p for p in manifests[parts[1]]['params']}
        ranges = []
        for word in parts[parts.index(':') + 1:]:
            pname, value = word.split('=', 1)
            m = re.fullmatch(r'(.+)@(\d+)\[([\d,]+)\]', value)
            if not m:
                continue
            p = params[pname]
            count = int(np.prod([int(d) for d in m[3].split(',')]))
            start = int(m[2])
            ranges.append((m[1], start, start + count * ELEMENT_BYTES[p['element']], bool(p.get('mut')), pname))
        for i, a in enumerate(ranges):
            for b in ranges[i + 1:]:
                if a[0] == b[0] and a[1] < b[2] and b[1] < a[2] and (a[3] or b[3]):
                    failures.append(f'{parts[1]}: {a[4]} and {b[4]} overlap in {a[0]}, and one is written')
    if len(failures) == before:
        print(f'direct calls: {launches} launches, none with a written tensor overlapping another of its tensors')


def static(args):
    trace = json.loads(Path(args.trace).read_text())
    dry = Path(args.dry)
    failures = []
    # Launches.
    python_uploads = []
    want = canonical_python(trace, Path(args.spawn), python_uploads)
    got = [l for l in (dry / 'launches-vx.txt').read_text().splitlines() if l]
    launches = sum(1 for l in want if l.startswith('L '))
    if args.binary and args.direct:
        direct_checks(args, got, failures)
    if want == got:
        print(f'launches: the same {launches} launches and {len(want) - launches} other events, in order')
    else:
        for i, (w, g) in enumerate(zip(want, got)):
            if w != g:
                failures.append(f'launch line {i}:\n  python {w}\n  vx     {g}')
                break
        if len(want) != len(got):
            failures.append(f'launch lines: python {len(want)}, vx {len(got)}')
    # A prefill's chunk uploads: the bytes of each `U` line (but a tensor map's), in order, against Python's.
    if python_uploads or (dry / 'uploads-vx.bin').exists():
        blob = (dry / 'uploads-vx.bin').read_bytes() if (dry / 'uploads-vx.bin').exists() else b''
        at, mine = 0, []
        for line in got:
            if line.startswith('U ') and not line.endswith(' maps') and '+' in line:
                n = int(line.rsplit('+', 1)[1])
                mine.append(hashlib.sha256(blob[at:at + n]).hexdigest())
                at += n
        if at != len(blob):
            failures.append(f'uploads-vx.bin: {len(blob)} bytes, the U lines account for {at}')
        bad = [i for i, (m, p) in enumerate(zip(mine, python_uploads)) if m != p]
        if len(mine) != len(python_uploads) or bad:
            failures.append(f'chunk uploads: {len(mine)} in the engine, {len(python_uploads)} in Python; '
                            f'differing: {bad[:5]}')
        else:
            print(f'chunk uploads: the same bytes in all {len(mine)}')
    # Buffers, fills and weights.
    allocations = {a['name']: a for a in trace['allocations']}
    used = set()
    in_chunk = in_step = False
    chunk_uploaded = set()
    for e in trace['events']:
        if e['event'] == 'launch':
            used.update(a['tensor']['alloc'] for a in e['args'] if 'tensor' in a)
        elif e['event'] in ('download_async',):
            used.add(e['tensor']['alloc'])
        elif e['event'] == 'collective' and in_step:
            used.update((e['input']['alloc'], e['output']['alloc']))
        elif e['event'] == 'matmul':
            used.add(e['workspace']['alloc'])
            used.update(t['alloc'] for t in e['operands'].values())
        elif e['event'] in ('chunk_begin', 'chunk_end', 'phase_begin', 'phase_end'):
            in_chunk = in_step = e['event'] in ('chunk_begin', 'phase_begin')
        elif e['event'] in ('step_begin', 'step_end'):
            in_step = e['event'] == 'step_begin'
        elif e['event'] == 'upload' and in_chunk:
            chunk_uploaded.add(e['tensor']['alloc'])
    # The buffers a chunk uploads to are checked by the chunk's U lines, not as first contents.
    chunk_names = {a['name'] for a in trace['allocations'] if a['id'] in chunk_uploaded}
    used_names = {a['name'] for a in trace['allocations'] if a['id'] in used}
    plan = (dry / 'plan-vx.txt').read_text().splitlines()
    buffers, fills, pieces, absorbs, dequants = {}, {}, [], [], []
    for line in plan:
        kind, rest = line.split(' ', 1)
        if kind == 'B':
            name, nbytes = rest.rsplit(' ', 1)
            buffers[name] = int(nbytes)
        elif kind == 'F':
            name, data = rest.rsplit(' ', 1)
            fills[name] = bytes.fromhex(data)
        elif kind == 'Z':  # zero when made (a peer buffer's part)
            fills[rest] = bytes(buffers[rest])
        elif kind == 'W':  # `rows` runs of nbytes, `stride` apart in the shard, back to back in the buffer
            name, at, shard, start, nbytes, widen, rows, stride = rest.rsplit(' ', 7)
            pieces.append((name, int(at), shard, int(start), int(nbytes), widen == '1', int(rows), int(stride)))
        elif kind == 'A':  # kv_b_proj's two bf16 absorbs, made from its codes and scale grid at upload
            uk, uv, cshard, cstart, sshard, sstart, cols, scols, row0, heads, nope, value = rest.split(' ')
            absorbs.append((uk, uv, cshard, int(cstart), sshard, int(sstart), int(cols), int(scols), int(row0),
                            int(heads), int(nope), int(value)))
        elif kind == 'D':  # a block-FP8 Linear's rows dequantized to bfloat16 at upload (prefill_wk='bf16')
            name, cshard, cstart, sshard, sstart, cols, scols, row0, nrows = rest.split(' ')
            dequants.append((name, cshard, int(cstart), sshard, int(sstart), int(cols), int(scols), int(row0), int(nrows)))
    for name in sorted(used_names - set(buffers)):
        failures.append(f'buffer {name}: Python uses it, the engine has none')
    # The engine uploads every weight up front, as the server's preload does; ResidentGLM on the recorder uploads
    # each on first use. A weight that these steps never use (the indexer's queries in a prompt shorter than
    # index_topk) is in the engine's plan only, which is right as long as none of the engine's launches uses it.
    log_text = '\n'.join(got)
    idle_weights = set()
    for name, nbytes in buffers.items():
        a = allocations.get(name)
        if a is None and name.startswith('w:') and f' {name}@' not in log_text and f'={name}@' not in log_text:
            idle_weights.add(name)
        elif a is None:
            failures.append(f'buffer {name}: Python has none')
        elif a['nbytes'] != nbytes:
            failures.append(f'buffer {name}: {nbytes} bytes, Python {a["nbytes"]}')
    print(f'buffers: {len(buffers)} in the engine, {len(used_names)} used by Python\'s steps'
          + (f'; {len(idle_weights)} weights these steps do not use' if idle_weights else ''))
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
        if (a['uploads'] and name not in fills and not name.startswith('w:') and name not in ('device.state',)
                and name not in chunk_names):
            failures.append(f'fill {name}: Python uploads first contents, the engine none')
    shards = {}
    expect = {}
    for name in buffers:
        if name.startswith('w:'):
            expect[name] = {(u[0], u[1]): u[2] for u in allocations[name]['uploads']} if name in allocations else {}
    checked = 0
    for name, at, shard, start, nbytes, widen, rows, stride in pieces:
        if name in idle_weights:
            continue
        f = shards.get(shard)
        if f is None:
            f = shards[shard] = open(Path(args.checkpoint) / shard, 'rb')
        if rows == 1:
            f.seek(start)
            raw = f.read(nbytes)
        else:
            f.seek(start)
            block = f.read((rows - 1) * stride + nbytes)
            raw = b''.join(block[r * stride:r * stride + nbytes] for r in range(rows))
        data = ((np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).tobytes() if widen else raw)
        sha = hashlib.sha256(data).hexdigest()
        if expect.get(name, {}).get((at, len(data))) != sha:
            failures.append(f'weight {name} at {at}: not Python\'s bytes')
        checked += 1
    covered = {}
    for name, at, _s, _f, nbytes, widen, rows, _stride in pieces:
        covered[name] = covered.get(name, 0) + nbytes * rows * (2 if widen else 1)
    # The absorbs: gpu/resident.py's _bf16_absorb of rows row0 .. of kv_b_proj, recomputed here from the shards.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from glm_vx.checkpoint import dequantize_block_fp8
    from gpu.resident import _bf16_bits
    for uk, uv, cshard, cstart, sshard, sstart, cols, scols, row0, heads, nope, value in absorbs:
        covered[uk] = covered.get(uk, 0) + heads * cols * nope * 2
        covered[uv] = covered.get(uv, 0) + heads * value * cols * 2
        if uk in idle_weights and uv in idle_weights:
            continue
        rows = heads * (nope + value)
        srows = (row0 + rows + 127) // 128
        with open(Path(args.checkpoint) / cshard, 'rb') as f:
            f.seek(cstart + row0 * cols)
            codes = np.frombuffer(f.read(rows * cols), np.uint8).reshape(rows, cols)
        with open(Path(args.checkpoint) / sshard, 'rb') as f:
            f.seek(sstart)
            scales = np.frombuffer(f.read(srows * scols * 4), np.float32).reshape(srows, scols)
        kv = dequantize_block_fp8(codes, scales, row_offset=row0).reshape(heads, nope + value, cols)
        for name, part in ((uk, kv[:, :nope, :].transpose(0, 2, 1)), (uv, kv[:, nope:, :])):
            data = _bf16_bits(np.ascontiguousarray(part)).tobytes()
            if expect.get(name, {}).get((0, len(data))) != hashlib.sha256(data).hexdigest():
                failures.append(f'weight {name}: not Python\'s bf16 absorb')
            checked += 1
    # The dequants: gpu/resident.py's _bf16_dequant of rows row0 .. of a block-FP8 Linear, recomputed from the shards.
    for name, cshard, cstart, sshard, sstart, cols, scols, row0, nrows in dequants:
        covered[name] = covered.get(name, 0) + nrows * cols * 2
        if name in idle_weights:
            continue
        srows = (row0 + nrows + 127) // 128
        with open(Path(args.checkpoint) / cshard, 'rb') as f:
            f.seek(cstart + row0 * cols)
            codes = np.frombuffer(f.read(nrows * cols), np.uint8).reshape(nrows, cols)
        with open(Path(args.checkpoint) / sshard, 'rb') as f:
            f.seek(sstart)
            scales = np.frombuffer(f.read(srows * scols * 4), np.float32).reshape(srows, scols)
        data = _bf16_bits(dequantize_block_fp8(codes, scales, row_offset=row0)).tobytes()
        if expect.get(name, {}).get((0, len(data))) != hashlib.sha256(data).hexdigest():
            failures.append(f'weight {name}: not Python\'s bf16 dequant')
        checked += 1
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
            # Both are correctly rounded (the engine's float32 powf, cosf and sinf; kernels/backend.py's float64
            # rounded once), so any difference is a failure.
            gap = np.abs(mine[differ].view(np.float32).astype(np.float64) - theirs[differ].view(np.float32))
            print(f'rope table: {differ.size} of {mine.size} words differ (at most {gap.max():.3g} apart), '
                  f'first at position {differ[0] // width}; the step buffers '
                  f'{"differ" if any(i % width >= width - 4 for i in differ) else "are the same"}')
            failures.append('device.positions: not the same bits as Python\'s table')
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
    vocab = args.vocab // args.ranks
    if args.ranks > 1:
        tokens = [(vx / f'r{r}' / 'tokens-vx.txt').read_text() for r in range(args.ranks)]
        differ = [r for r in range(args.ranks) if tokens[r] != tokens[0]]
        if differ:
            failures.append(f'ranks {differ}: other tokens than rank 0')
        else:
            print(f'ranks: the same tokens on all {args.ranks}')
        vx = vx / 'r0'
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
    p.add_argument('--binary', default=str(ROOT / 'host' / 'build' / 'glm_decode'),
                   help='the program whose direct kernels --static checks ("" to skip)')
    p.add_argument('--direct', default=str(ROOT / 'host' / 'build' / 'decode_kernels' / 'direct.txt'))
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--vx')
    p.add_argument('--py')
    p.add_argument('--rope', help="the table glm_decode used (its rope-vx.bin, or the --rope-table it was given)")
    p.add_argument('--vocab', type=int, default=154880)
    p.add_argument('--ranks', type=int, default=1, help='--gpu: a job of N ranks, --vx holding r0..r<N-1>')
    args = p.parse_args()
    if args.static:
        return static(args)
    if args.gpu:
        return gpu(args)
    p.error('pass --static or --gpu')


if __name__ == '__main__':
    sys.exit(main())
