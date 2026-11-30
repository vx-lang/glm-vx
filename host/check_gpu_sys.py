#!/usr/bin/env python3
"""Check host/build/gpu_sys_check (#71, step 2) against the Python launchers, byte for byte.

Static part, on any machine (also `--static-only`):
- the manifests of scale and fp8_matvec_cvt_tiles say what host/gpu_sys_check/check.vx assumes:
  the parameters in order, the launch shape, and `maxnreg: 96` for fp8_matvec_cvt_tiles;
- the PTX file the check loads carries `.maxnreg 96` on its entry;
- the program carries both kernels as Vx's direct calls will launch them, and each is the kernel
  gpu/spawn/build.py wrote, apart from its name, label numbers and the `.maxnreg` line.

GPU part: writes the inputs, runs the program, then launches the same kernels on the same inputs
with gpu/spawn/launch.py (the PTX, as SpawnKernel) and gpu/spawn/vx_launch.py (Vx's library, as
VxKernel), and compares the bits:
- scale: Vx direct call = its graph replay = SpawnKernel = VxKernel = NumPy's x * alpha;
- fp8_matvec_cvt_tiles: Vx direct call (no register budget) = its graph replay = VxKernel; the
  PTX path (`.maxnreg 96`) = its graph replay = SpawnKernel; and each of those = the `_ref`
  build's bits, the integer decode (gpu/test_spawn_hardware.py checks sm_90 = _ref the same way).
- the captured graph has 3 nodes, so Vx's runtime launched both direct calls on the gpu_sys stream.

Run from the repo root, after gpu/spawn/build.sh (with VX_DISPATCH_LIB, so the libraries exist)
and host/build.sh.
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
    """An entry without its name, label numbers and `.maxnreg` line (build.py's same_kernel, per entry)."""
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
                failures.append(f'{name}: {len(same)} of the program\'s kernels {sorted(carried)} are build.py\'s')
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--spawn', type=Path, default=ROOT / 'gpu/build/spawn', help="gpu/spawn/build.sh's output")
    parser.add_argument('--binary', type=Path, default=ROOT / 'host/build/gpu_sys_check')
    parser.add_argument('--work', type=Path, required=True, help='a folder for the inputs and results')
    parser.add_argument('--static-only', action='store_true', help='only the checks that need no GPU')
    args = parser.parse_args()
    failures = static_checks(args.spawn, args.binary)
    print(f'static: {"ok" if not failures else "FAILED"}')
    for f in failures:
        print('  ' + f)
    if args.static_only:
        return 1 if failures else 0

    args.work.mkdir(parents=True, exist_ok=True)
    x, codes, scales, cx = inputs(np.random.default_rng(71))
    for name, array in (('scale_x', x), ('cvt_weight', codes), ('cvt_scales', scales), ('cvt_x', cx)):
        (args.work / f'{name}.bin').write_bytes(array.tobytes())
    run = subprocess.run([str(args.binary), str(args.work), str(args.spawn / 'fp8_matvec_cvt_tiles.ptx')],
                         capture_output=True, text=True)
    print(run.stdout, end='')
    print(run.stderr, end='', file=sys.stderr)
    if run.returncode:
        print(f'gpu_sys_check exited {run.returncode}')
        return 1
    # Right bytes from a graph replay do not show that Vx launched on the gpu_sys stream: a launch on
    # another stream would run at once, during the capture, and write the same bytes. Only one on the
    # capturing stream becomes a node, so the graph must hold all three launches.
    nodes = re.search(r'^graph: (\d+) nodes$', run.stdout, re.M)
    if not nodes or int(nodes.group(1)) != 3:
        print(f'graph: want 3 nodes (two Vx direct calls and one PTX launch), got {nodes.group(1) if nodes else "no count"}')
        return 1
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
    report = {}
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
    (args.work / 'result.json').write_text(json.dumps({'bits_equal': report, 'failures': failures}, indent=2) + '\n')
    print('ok' if not failures else 'FAILED: ' + '; '.join(failures))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
