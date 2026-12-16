#!/usr/bin/env python3
"""Check host/build/gpu_sys_check (#71, step 2) against the Python host, byte for byte.

Static part, on any machine (also `--static-only`):
- the manifests of scale and fp8_matvec_cvt_tiles say what host/gpu_sys_check/check.vx assumes:
  the parameters in order, the launch shape, and `maxnreg: 96` for fp8_matvec_cvt_tiles;
- the PTX file the check loads carries `.maxnreg 96` on its entry;
- the program carries both kernels as Vx's direct calls will launch them, and each is the kernel
  gpu/spawn/build_kernel.sh wrote, apart from its name, label numbers and the `.maxnreg` line;
- the four fp8_gemm manifests say what host/glm_host/fp8_gemm.vx passes: parameters, blocks and
  dynamic shared memory.

GPU part, one mode of the program each (`--modes`, all by default):
- direct: scale and fp8_matvec_cvt_tiles by direct calls, the PTX path and a graph of the three,
  against gpu/spawn/launch.py (SpawnKernel), gpu/spawn/vx_launch.py (VxKernel), NumPy and the
  `_ref` build; the graph holds 3 nodes, so Vx's runtime launched both direct calls on the
  gpu_sys stream; `--device N` runs it on device N's primary context (Vx #4424: Vx up to 8b955de6e
  launches a direct call on device 0 whatever the calling thread's GPU, so N > 0 fails there);
- lifetimes: memory dropped after a capture stays allocated while the graph lives, the replay
  works, and the graph's drop frees it; a graph of a PTX launch replays after its Kernel drops;
  another Gpu value's memory and kernel are refused in a capture;
- mixed-view: a view of another Gpu value's memory in a capture stops the program;
- fp8-gemm: glm_host's dense and grouped FP8 GEMMs against gpu/fp8_gemm.py's FP8GEMM and
  FP8GroupedGEMM on the same inputs (and the same plans);
- peer: a one-rank job's peer buffer, zeroed, then written by a direct call;
- bf16-matmul: gpu_sys's Bf16Matmul against gpu/cublaslt.py's on the same cuBLASLt.

Run from the repo root, after gpu/spawn/build.sh (with VX_DISPATCH_LIB, so the libraries exist),
gpu/spawn/fp8_gemm/build.sh and host/build.sh. The peer mode needs Vx's collectives to find
libnccl.so.2 (VX_NCCL_LIB).
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ALPHA = np.float32(0.75)  # check.vx's alpha()
SCALE_N = 100003  # not a multiple of 256: the last block has a tail
CVT_ROWS, CVT_COLS = 2048, 6144  # gpu/test_spawn_hardware.py's CVT_PAIRS case, o_proj's shape on one rank
MAXNREG = 96

CVT_PARAMS = [('out', 'memref', 'f32', 1, True), ('weight', 'memref', 'u32', 1, False), ('scales', 'memref', 'f32', 1, False),
              ('x', 'memref', 'f32', 1, False), ('rows', 'scalar', 'i32', None, None), ('cols', 'scalar', 'i32', None, None)]
SCALE_PARAMS = [('out', 'memref', 'f32', 1, True), ('x', 'memref', 'f32', 1, False), ('alpha', 'scalar', 'f32', None, None),
                ('n', 'scalar', 'i32', None, None)]


def params_of(manifest):
    return [(p['name'], p['kind'], p.get('element', p.get('type')), p.get('rank'), p.get('mut')) for p in manifest['params']]


def entries(ptx):
    """Each `.visible .entry NAME(...) { ... }` of a PTX text, by name."""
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


def static_checks(spawn, binary):
    failures = []
    cvt = json.loads((spawn / 'fp8_matvec_cvt_tiles.json').read_text())
    scale = json.loads((spawn / 'scale.json').read_text())
    if params_of(cvt) != CVT_PARAMS:
        failures.append(f'fp8_matvec_cvt_tiles takes {params_of(cvt)}, check.vx passes {CVT_PARAMS}')
    if params_of(scale) != SCALE_PARAMS:
        failures.append(f'scale takes {params_of(scale)}, check.vx passes {SCALE_PARAMS}')
    if cvt['launch'].get('block') != 128 or cvt['launch'].get('grid') != [{'computed': '((rows - 1) / 8) + 1'}]:
        failures.append(f'fp8_matvec_cvt_tiles launches {cvt["launch"]}; check.vx launches (rows - 1) / 8 + 1 blocks of 128')
    if cvt.get('maxnreg') != MAXNREG or cvt.get('dynamic_shared_bytes'):
        failures.append(f'fp8_matvec_cvt_tiles: maxnreg {cvt.get("maxnreg")}, dynamic shared {cvt.get("dynamic_shared_bytes")}')
    ptx = (spawn / 'fp8_matvec_cvt_tiles.ptx').read_text()
    entry = entries(ptx).get(cvt['entry'], '')
    if not re.search(rf'^\.maxnreg {MAXNREG}$', entry, re.M):
        failures.append('the PTX path has no `.maxnreg 96` on its entry')
    images = {i.decode() for i in re.findall(rb'image=(.*?)\x00', binary.read_bytes(), re.S)}
    if len(images) != 1:
        failures.append(f'the program carries {len(images)} distinct kernel images, not 1')
    else:
        carried = entries(images.pop())
        for name, manifest in (('scale', scale), ('fp8_matvec_cvt_tiles', cvt)):
            want = normalized(entries((spawn / f'{name}.ptx').read_text())[manifest['entry']], manifest['entry'])
            same = [k for k, body in carried.items() if normalized(body, k) == want]
            if len(same) != 1:
                failures.append(f'{name}: {len(same)} of the program\'s kernels {sorted(carried)} are build_kernel.sh\'s')
            elif '.maxnreg' in carried[same[0]]:
                failures.append(f'{name}: the direct call\'s kernel has a .maxnreg')
    return failures


def inputs(rng):
    """scale's x, and fp8_matvec_cvt_tiles' arguments as gpu/test_spawn_hardware.py's _cvt_matvec_args makes them."""
    x = rng.normal(size=SCALE_N).astype('f4')
    codes = rng.integers(0, 256, size=CVT_ROWS * CVT_COLS, dtype=np.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0  # no NaN codes
    scales = rng.uniform(0.001, 0.1, size=-(-CVT_ROWS // 128) * -(-CVT_COLS // 128)).astype('f4')
    cx = rng.normal(size=CVT_COLS).astype('f4')
    return x, codes, scales, cx


def python_results(spawn, x, codes, scales, cx):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))  # run as host/check_gpu_sys.py: gpu/ is the repo root's
    from gpu.runtime import CUDAContext
    from gpu.spawn.launch import SpawnKernel
    from gpu.spawn.vx_launch import VxKernel
    context = CUDAContext(primary=True, minimum_compute_capability=(9, 0))
    up = lambda a: context.tensor(a.shape, str(a.dtype), a.tobytes())
    down = lambda t: np.frombuffer(t.download(), dtype=t.dtype).copy()
    words = codes.view(np.uint32)
    out = {}
    try:
        for how in ('spawn', 'vx'):
            t = context.tensor((SCALE_N,), 'float32')
            kernel_args = dict(out=t, x=up(x), alpha=float(ALPHA), n=SCALE_N)
            if how == 'spawn':
                SpawnKernel(context, spawn / 'scale.ptx').launch(**kernel_args)
            else:
                VxKernel(spawn / 'scale.ptx')(**kernel_args)
            context.synchronize()
            out[f'scale_{how}'] = down(t)
        for how, name in (('spawn', 'fp8_matvec_cvt_tiles'), ('vx', 'fp8_matvec_cvt_tiles'), ('ref', 'fp8_matvec_cvt_tiles_ref')):
            t = context.tensor((CVT_ROWS,), 'float32')
            kernel_args = dict(out=t, weight=up(words), scales=up(scales), x=up(cx), rows=CVT_ROWS, cols=CVT_COLS)
            if how == 'vx':
                VxKernel(spawn / f'{name}.ptx')(**kernel_args)
            else:
                SpawnKernel(context, spawn / f'{name}.ptx').launch(**kernel_args)
            context.synchronize()
            out[f'cvt_{how}'] = down(t)
    finally:
        context.close()
    return out


FP8_PARAMS = {
    'fp8_gemm_m64': [('maps', 'memref', 'u8', 1, False), ('a_scale', 'memref', 'f32', 1, False),
                     ('b_scale', 'memref', 'f32', 1, False), ('out', 'memref', 'f32', 1, True),
                     ('out_bf16', 'memref', 'u16', 1, True), ('rows_m', 'scalar', 'i32', None, None),
                     ('rows_n', 'scalar', 'i32', None, None), ('cols', 'scalar', 'i32', None, None),
                     ('splits', 'scalar', 'i32', None, None), ('split_blocks', 'scalar', 'i32', None, None),
                     ('bf16_out', 'scalar', 'i32', None, None)],
    'fp8_gemm_reduce': [('partial', 'memref', 'f32', 1, False), ('out', 'memref', 'f32', 1, True),
                        ('out_bf16', 'memref', 'u16', 1, True), ('count', 'scalar', 'i32', None, None),
                        ('splits', 'scalar', 'i32', None, None), ('bf16_out', 'scalar', 'i32', None, None)],
    'fp8_gemm_grouped_plan': [('tiles', 'memref', 'i32', 1, True), ('ranges', 'memref', 'i32', 2, True),
                              ('offsets', 'memref', 'i32', 1, False), ('experts', 'scalar', 'i32', None, None),
                              ('tiles_max', 'scalar', 'i32', None, None)],
    'fp8_gemm_grouped_m64': [('maps', 'memref', 'u8', 1, False), ('a_scale', 'memref', 'f32', 1, False),
                             ('b_scale', 'memref', 'f32', 1, False), ('out', 'memref', 'f32', 2, True),
                             ('out_bf16', 'memref', 'bf16', 2, True), ('tiles', 'memref', 'i32', 1, False),
                             ('ranges', 'memref', 'i32', 2, False), ('rows_m', 'scalar', 'i32', None, None),
                             ('rows_n', 'scalar', 'i32', None, None), ('cols', 'scalar', 'i32', None, None),
                             ('tiles_max', 'scalar', 'i32', None, None), ('bf16_out', 'scalar', 'i32', None, None)],
}
# glm_host/fp8_gemm.vx's blocks and dynamic shared memory for each kernel.
FP8_LAUNCH = {'fp8_gemm_m64': (160, 98368), 'fp8_gemm_reduce': (256, 0), 'fp8_gemm_grouped_plan': (1024, 0),
              'fp8_gemm_grouped_m64': (160, 98368)}
# check.vx's fp8-gemm cases (fp8.vx): name, (m, n, k, bf16) dense or (rows, n, k, experts, bf16) grouped.
DENSE_CASES = [('d1', 200, 6144, 2048, False), ('d2', 16, 2048, 6144, True)]
GROUPED_CASES = [('g1', 1152, 256, 6144, 257, False), ('g2', 1152, 6144, 256, 257, True)]
# lt.vx's bf16-matmul cases: name, m, n, k, and its 32 MiB workspace.
MATMUL_CASES = [('b1', 61, 256, 6144), ('b2', 128, 32, 6144)]
LT_WORKSPACE = 32 << 20
LIFETIME_BYTES = 16777216 * 4
PEER_N = 262144
MODES = ('direct', 'lifetimes', 'mixed-view', 'fp8-gemm', 'peer', 'bf16-matmul')


def fp8_static_checks(fp8_dir):
    failures = []
    for name, want in FP8_PARAMS.items():
        manifest = json.loads((fp8_dir / f'{name}.json').read_text())
        if params_of(manifest) != want:
            failures.append(f'{name} takes {params_of(manifest)}, glm_host passes {want}')
        block, shared = FP8_LAUNCH[name]
        if manifest['launch'].get('block') != block or manifest.get('dynamic_shared_bytes', 0) != shared:
            failures.append(f'{name}: block {manifest["launch"].get("block")} and {manifest.get("dynamic_shared_bytes")} '
                            f'bytes of dynamic shared memory; glm_host launches {block} and {shared}')
        if manifest.get('maxnreg') is not None:
            failures.append(f'{name} has a register budget, which glm_host does not expect')
    return failures


def run_mode(args, mode, *extra):
    """The program in one mode: (returncode, stdout + stderr)."""
    run = subprocess.run([str(args.binary), mode, *map(str, extra)], capture_output=True, text=True)
    out = run.stdout + run.stderr
    print(out, end='')
    return run.returncode, out


def lines(out, pattern):
    return [m.groups() for m in re.finditer(pattern, out, re.M)]


def context_of():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))  # run as host/check_gpu_sys.py: gpu/ is the repo root's
    from gpu.runtime import CUDAContext
    return CUDAContext(primary=True, minimum_compute_capability=(9, 0))


def bits_equal(name, got, want, failures, report):
    same = got.shape == want.shape and got.tobytes() == want.tobytes()
    report[name] = same
    print(f'{name}: {"=" if same else "!="} Python ({got.size} values)')
    if not same:
        failures.append(f'{name}: differs from Python')
    return same


def check_direct(args, failures, report):
    x, codes, scales, cx = inputs(np.random.default_rng(71))
    for name, array in (('scale_x', x), ('cvt_weight', codes), ('cvt_scales', scales), ('cvt_x', cx)):
        (args.work / f'{name}.bin').write_bytes(array.tobytes())
    extra = (args.device,) if args.device else ()  # the Python results stay on device 0: the same bits on any H200
    code, out = run_mode(args, 'direct', args.work, args.spawn / 'fp8_matvec_cvt_tiles.ptx', *extra)
    if code:
        failures.append(f'direct: gpu_sys_check exited {code}')
        return
    # Right bytes from a graph replay do not show that Vx launched on the gpu_sys stream: a launch on
    # another stream would run at once, during the capture, and write the same bytes. Only one on the
    # capturing stream becomes a node, so the graph must hold all three launches.
    nodes = lines(out, r'^graph: (\d+) nodes$')
    if nodes != [('3',)]:
        failures.append(f'direct: want a graph of 3 nodes (two Vx direct calls and one PTX launch), got {nodes}')
    else:
        print('graph: 3 nodes, so both direct calls were launched on the capturing gpu_sys stream')
    vx = {name: np.fromfile(args.work / f'vx_{name}.bin', dtype='f4')
          for name in ('scale_direct', 'scale_graph', 'cvt_direct', 'cvt_direct_graph', 'cvt_ptx', 'cvt_ptx_graph')}
    py = python_results(args.spawn, x, codes, scales, cx)
    want_scale = x * ALPHA
    groups = {
        'scale': [('numpy', want_scale), ('vx direct', vx['scale_direct']), ('vx graph', vx['scale_graph']),
                  ('SpawnKernel', py['scale_spawn']), ('VxKernel', py['scale_vx'])],
        'fp8_matvec_cvt_tiles': [('_ref (SpawnKernel)', py['cvt_ref']), ('vx direct', vx['cvt_direct']),
                                 ('vx direct graph', vx['cvt_direct_graph']), ('VxKernel', py['cvt_vx']),
                                 ('vx PTX .maxnreg 96', vx['cvt_ptx']), ('vx PTX graph', vx['cvt_ptx_graph']),
                                 ('SpawnKernel .maxnreg 96', py['cvt_spawn'])],
    }
    for kernel, results in groups.items():
        base_name, base = results[0]
        report[kernel] = {}
        for name, got in results[1:]:
            same = got.shape == base.shape and np.array_equal(got.view(np.uint32), base.view(np.uint32))
            report[kernel][name] = same
            print(f'{kernel}: {name} {"=" if same else "!="} {base_name} ({got.size} values)')
            if not same:
                failures.append(f'{kernel}: {name} differs from {base_name}')
        if not np.isfinite(base).all() or not np.abs(base).max() > 0:
            failures.append(f'{kernel}: the reference is not finite or is all zeros')


def check_lifetimes(args, failures, report):
    code, out = run_mode(args, 'lifetimes', args.spawn / 'scale.ptx')
    if code:
        failures.append(f'lifetimes: gpu_sys_check exited {code}')
        return
    sizes = [int(g[0]) for g in lines(out, r'^lifetimes: memory of (\d+) bytes')]
    rose = lines(out, r'^lifetimes: free memory rose by (-?\d+) bytes$')
    wrong = lines(out, r"^lifetimes: replay after the kernel's drop: (\d+) of (\d+) values are not 0\.75$")
    refused = lines(out, r'^mixed: (.*) refused: (.*)$')
    report['lifetimes'] = {'allocation sizes (before the drop, after it, after the graph)': sizes,
                           'free memory rose': int(rose[0][0]) if rose else None,
                           'refusals': [r[0] for r in refused]}
    if lines(out, r'^lifetimes: graph of (\d+) nodes$') != [('1',)]:
        failures.append('lifetimes: the capture of one direct call is not a graph of 1 node')
    if len(sizes) != 3 or sizes[0] < LIFETIME_BYTES or sizes[1] != sizes[0] or sizes[2] != 0:
        failures.append(f'lifetimes: allocation sizes {sizes}: want the memory kept after its drop, freed with the graph')
    if 'lifetimes: replay after the memory\'s drop: ok' not in out:
        failures.append('lifetimes: no replay after the memory dropped')
    if not rose or int(rose[0][0]) < LIFETIME_BYTES // 2:
        print(f'note: free memory rose by {rose} after the graph dropped (the allocation check above is the one required)')
    if wrong != [('0', '16777216')]:
        failures.append(f'lifetimes: the replay after the kernel dropped gave {wrong}')
    if len(refused) != 3 or 'ALLOWED' in out:
        failures.append(f'mixed: want 3 refusals and nothing allowed, got {refused}')
    if lines(out, r'^mixed: the capture recorded (\d+) nodes$') != [('0',)]:
        failures.append('mixed: the refused capture recorded nodes')


def check_mixed_view(args, failures, report):
    code, out = run_mode(args, 'mixed-view')
    stopped = code != 0 and "a view of device memory in a CUDA graph capture of another Gpu value's values" in out
    report['mixed-view'] = {'exit code': code, 'stopped with the message': stopped}
    if not stopped or 'ALLOWED' in out:
        failures.append(f'mixed-view: want the program stopped by gpu_sys\'s message, got exit code {code}')


def check_fp8(args, failures, report):
    sys.path.insert(0, str(ROOT)) if str(ROOT) not in sys.path else None
    from gpu import fp8_gemm as F
    cases = {}
    for i, (name, m, n, k, bf16) in enumerate(DENSE_CASES):
        a, a_scale, b, b_scale = F.random_case(m, n, k, seed=100 + i)
        cases[name] = (a, a_scale, b, b_scale)
        for part, array in (('a', a), ('as', a_scale), ('b', b), ('bs', b_scale)):
            (args.work / f'{name}_{part}.bin').write_bytes(np.ascontiguousarray(array).tobytes())
    for i, (name, rows, n, k, experts, bf16) in enumerate(GROUPED_CASES):
        a, a_scale, b, b_scale, offsets = F.random_grouped_case(rows, experts, n, k, seed=200 + i)
        cases[name] = (a, a_scale, b, b_scale, offsets)
        for part, array in (('a', a), ('as', a_scale), ('b', b), ('bs', b_scale), ('off', offsets.astype(np.int32))):
            (args.work / f'{name}_{part}.bin').write_bytes(np.ascontiguousarray(array).tobytes())
    code, out = run_mode(args, 'fp8-gemm', args.work, args.fp8_gemm)
    if code:
        failures.append(f'fp8-gemm: gpu_sys_check exited {code}')
        return
    sms = int(lines(out, r'^fp8-gemm: (\d+) SMs$')[0][0])
    context = context_of()
    report['fp8-gemm'] = {}
    try:
        up = lambda a, dtype=None: context.tensor((a.size,), dtype or str(a.dtype), np.ascontiguousarray(a).tobytes())
        down = lambda t, dtype: np.frombuffer(t.download(), dtype=dtype).copy()
        dense = F.FP8GEMM(context, args.fp8_gemm, sms=sms)
        for name, m, n, k, bf16 in DENSE_CASES:
            p = F.plan(m, n, k, sms=sms)
            vx_plan = lines(out, rf'^fp8-gemm {name}: plan m {m} n {n} k {k} splits (\d+) split_blocks (\d+) grid (\d+)$')
            if vx_plan != [(str(p.splits), str(p.split_blocks), str(p.grid))]:
                failures.append(f'fp8-gemm {name}: Vx planned {vx_plan}, Python {p}')
            a, a_scale, b, b_scale = cases[name]
            dtype = 'uint16' if bf16 else 'float32'
            c = context.tensor((m * n,), dtype)
            dense.gemm(up(a), up(a_scale), up(b), up(b_scale), c, m=m, n=n, k=k)
            context.synchronize()
            want = down(c, dtype)
            got = np.fromfile(args.work / f'vx_{name}.bin', dtype=dtype)
            report['fp8-gemm'][name] = {'splits': p.splits, 'bits equal': bits_equal(f'fp8-gemm {name}', got, want, failures, {})}
            if not np.all(np.isfinite(want.view(np.uint16) if bf16 else want)) or not np.any(want):
                failures.append(f'fp8-gemm {name}: the Python result is not finite or is all zeros')
        grouped = F.FP8GroupedGEMM(context, args.fp8_gemm)
        for name, rows, n, k, experts, bf16 in GROUPED_CASES:
            a, a_scale, b, b_scale, offsets = cases[name]
            tiles_max = F.grouped_tiles_max(rows, experts)
            tiles = context.tensor((1 + 3 * tiles_max,), 'int32', bytes(4 * (1 + 3 * tiles_max)))
            grouped.plan(up(offsets.astype(np.int32)), tiles, rows=rows, experts=experts)
            dtype = 'uint16' if bf16 else 'float32'
            c = context.tensor((rows * n,), dtype)
            grouped.gemm(up(a), up(a_scale), up(b), up(b_scale), c, tiles, rows=rows, n=n, k=k, experts=experts)
            context.synchronize()
            got = np.fromfile(args.work / f'vx_{name}.bin', dtype=dtype)
            got_tiles = np.fromfile(args.work / f'vx_{name}_tiles.bin', dtype='int32')
            report['fp8-gemm'][name] = {
                'bits equal': bits_equal(f'fp8-gemm {name}', got, down(c, dtype), failures, {}),
                'tile table equal': bits_equal(f'fp8-gemm {name} tiles', got_tiles, down(tiles, 'int32'), failures, {})}
    finally:
        context.close()


def check_peer(args, failures, report):
    code, out = run_mode(args, 'peer')
    report['peer'] = {'exit code': code}
    if code:
        failures.append(f'peer: gpu_sys_check exited {code}')
        return
    part = lines(out, r"^peer: (\d+) ranks; rank (\d+)'s part is in an allocation of (\d+) bytes$")
    zeros = lines(out, r'^peer: (\d+) of (\d+) bytes are not zero after create$')
    wrong = lines(out, r'^peer: after a direct call of scale on the part, (\d+) of (\d+) values are not 0\.75$')
    report['peer'].update({'part': part, 'after create': zeros, 'after the direct call': wrong})
    if lines(out, r'^peer: rank (\d+) of (\d+)$') != [('0', '1')]:
        failures.append('peer: not rank 0 of a one-rank job')
    if len(part) != 1 or part[0][:2] != ('1', '0') or int(part[0][2]) < PEER_N * 4:
        failures.append(f'peer: the part is {part}')
    if zeros != [('0', str(PEER_N * 4))]:
        failures.append(f'peer: after create {zeros}')
    if wrong != [('0', str(PEER_N))]:
        failures.append(f'peer: after the direct call {wrong}')
    if 'peer: left the job' not in out:
        failures.append('peer: did not leave the job')


def check_bf16(args, failures, report):
    rng = np.random.default_rng(73)
    cases = {}
    for name, m, n, k in MATMUL_CASES:
        mp = -(-m // 4) * 4
        x = (rng.normal(size=(mp, k)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        w = ((rng.normal(size=(n, k)) * 0.02).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        cases[name] = (mp, x, w)
        (args.work / f'{name}_x.bin').write_bytes(x.tobytes())
        (args.work / f'{name}_w.bin').write_bytes(w.tobytes())
    code, out = run_mode(args, 'bf16-matmul', args.work)
    if code:
        failures.append(f'bf16-matmul: gpu_sys_check exited {code}')
        return
    context = context_of()
    report['bf16-matmul'] = {}
    try:
        from gpu.cublaslt import Bf16Matmul, CublasLt
        lt = CublasLt(context)
        vx_version = lines(out, r'^bf16-matmul: cuBLASLt (\d+)$')
        if vx_version != [(str(lt.version),)]:
            failures.append(f'bf16-matmul: Vx linked cuBLASLt {vx_version}, Python loads {lt.version}')
        report['bf16-matmul']['cuBLASLt'] = lt.version
        for name, m, n, k in MATMUL_CASES:
            mp, x, w = cases[name]
            matmul = Bf16Matmul(lt, m, n, k, workspace_bytes=LT_WORKSPACE)
            out_t = context.tensor((mp * n,), 'float32')
            matmul(out_t, context.tensor((mp * k,), 'uint16', x.tobytes()), context.tensor((n * k,), 'uint16', w.tobytes()))
            context.synchronize()
            want = np.frombuffer(out_t.download(), dtype='float32')
            got = np.fromfile(args.work / f'vx_{name}.bin', dtype='float32')
            report['bf16-matmul'][name] = bits_equal(f'bf16-matmul {name}', got, want, failures, {})
            if not np.isfinite(want).all() or not np.any(want):
                failures.append(f'bf16-matmul {name}: the Python result is not finite or is all zeros')
            matmul.close()
        lt.close()
    finally:
        context.close()


CHECKS = {'direct': check_direct, 'lifetimes': check_lifetimes, 'mixed-view': check_mixed_view, 'fp8-gemm': check_fp8,
          'peer': check_peer, 'bf16-matmul': check_bf16}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--spawn', type=Path, default=ROOT / 'gpu/build/spawn', help="gpu/spawn/build.sh's output")
    parser.add_argument('--fp8-gemm', type=Path, default=ROOT / 'gpu/build/spawn/fp8_gemm', help="gpu/spawn/fp8_gemm/build.sh's output")
    parser.add_argument('--binary', type=Path, default=ROOT / 'host/build/gpu_sys_check')
    parser.add_argument('--work', type=Path, required=True, help='a folder for the inputs and results')
    parser.add_argument('--modes', default=','.join(MODES), help=f'comma-separated, of {", ".join(MODES)}')
    parser.add_argument('--static-only', action='store_true', help='only the checks that need no GPU')
    parser.add_argument('--device', type=int, default=0,
                        help="direct mode on this device's primary context (Vx #4424: a direct call runs on the "
                             "calling thread's GPU)")
    args = parser.parse_args()
    failures = static_checks(args.spawn, args.binary) + fp8_static_checks(args.fp8_gemm)
    print(f'static: {"ok" if not failures else "FAILED"}')
    for f in failures:
        print('  ' + f)
    if args.static_only:
        return 1 if failures else 0
    modes = [m for m in args.modes.split(',') if m]
    unknown = sorted(set(modes) - set(MODES))
    if unknown:
        parser.error(f'unknown modes {unknown}')
    args.work.mkdir(parents=True, exist_ok=True)
    report = {}
    for mode in modes:
        before = len(failures)
        print(f'--- {mode}')
        try:
            CHECKS[mode](args, failures, report)
        except Exception as error:  # one mode's crash is that mode's failure, and the others still run
            failures.append(f'{mode}: {type(error).__name__}: {error}')
        print(f'--- {mode}: {"ok" if len(failures) == before else "FAILED"}')
    (args.work / 'result.json').write_text(json.dumps({'results': report, 'failures': failures}, indent=2) + '\n')
    print('ok' if not failures else 'FAILED: ' + '; '.join(failures))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
