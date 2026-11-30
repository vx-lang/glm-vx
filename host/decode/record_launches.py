#!/usr/bin/env python3
"""Record the Python host's decode step (gpu/resident.py device_step) as a list of launches, with no GPU.

ResidentGLM runs on a recording context: its tensors hold no data, only their allocation, offset, shape and
dtype; its kernels record each launch (the kernel, its grid and block, and each argument: a scalar's value, or a
tensor's allocation, byte offset, shape and dtype). Allocations are named by the ResidentGLM attribute that holds
them (`_inputs`, `latents[2]`, `w:model.layers.0.self_attn.q_a_proj:fp8:codes`), so the Vx host
(host/decode) can be checked against the same names, launch by launch (host/decode/check_decode.py --static).

    python host/decode/record_launches.py --checkpoint PROXY --layers 4 --max-tokens 4096 --out launches.json

The options are gpu/tp_serve.py's OPTIONS with the README serve command's decode options, at one rank.
"""
import argparse
import ctypes as C
import contextlib
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# The README serve command's decode options (its prefill options do not change device_step).
DECODE_OPTIONS = dict(moe_down2=True, fuse_router=True, device_decode=True, moe_mma=True, fuse_mla_q=True,
                      topk_bitmap=True)
_SIZES = {'float32': 4, 'int32': 4, 'uint32': 4, 'uint16': 2, 'uint8': 1, 'int64': 8, 'uint64': 8, 'float64': 8}


class Allocation:
    def __init__(self, recorder, nbytes, dtype, shape):
        self.id = len(recorder.allocations)
        self.nbytes, self.dtype, self.shape = nbytes, dtype, tuple(shape)
        self.name = None
        self.uploads = []  # (offset, nbytes, sha256) in order
        recorder.allocations.append(self)


class Tensor:
    def __init__(self, recorder, allocation, shape, dtype, offset=0):
        self.recorder, self.allocation = recorder, allocation
        self.shape, self.dtype, self.offset = tuple(int(s) for s in shape), dtype, int(offset)
        self.nbytes = int(np.prod(self.shape)) * _SIZES[dtype]
        assert self.offset + self.nbytes <= allocation.nbytes, 'view past its allocation'

    @property
    def size(self):
        return int(np.prod(self.shape))

    @property
    def pointer(self):
        return 0x10000000 * (self.allocation.id + 1) + self.offset

    closed = False

    def view(self, shape, dtype=None, offset=0):
        return Tensor(self.recorder, self.allocation, shape, dtype or self.dtype, self.offset + offset)

    def upload(self, data):
        raw = bytes(memoryview(data))
        assert len(raw) == self.nbytes, 'upload size mismatch'
        if self.recorder.capturing:
            raise RuntimeError('upload while capturing')
        self.allocation.uploads.append((self.offset, len(raw), hashlib.sha256(raw).hexdigest()))
        self.recorder.log('upload', tensor=self.describe(), sha256=hashlib.sha256(raw).hexdigest())
        return self

    def download(self):
        return bytes(self.nbytes)

    def copy_from(self, source, stream=None):
        self.recorder.log('copy', dst=self.describe(), src=source.describe())
        return self

    def download_async(self, host, *, stream, offset=0):
        self.recorder.log('download_async', tensor=self.describe(), host_offset=offset)
        return self

    def close(self):
        pass

    def describe(self):
        return {'alloc': self.allocation.id, 'offset': self.offset, 'shape': list(self.shape), 'dtype': self.dtype}


class Kernel:
    def __init__(self, recorder, module, name):
        self.recorder, self.module, self.name = recorder, module, name

    def launch(self, grid, block, args=(), *, shared_bytes=0, stream=None):
        described = []
        for a in args:
            if isinstance(a, Tensor):
                described.append({'tensor': a.describe()})
            else:
                kind = {C.c_int32: 'i32', C.c_float: 'f32', C.c_int64: 'i64', C.c_uint32: 'u32'}.get(type(a))
                if kind is None:
                    raise TypeError(f'{self.name}: argument {a!r}')
                value = a.value
                if kind == 'f32':
                    value = {'f32': value, 'bits': int(np.float32(value).view(np.uint32))}
                described.append({kind: value})
        grid = list(grid) if isinstance(grid, (tuple, list)) else [grid]
        block = list(block) if isinstance(block, (tuple, list)) else [block]
        self.recorder.log('launch', path='hand', module=self.module, kernel=self.name, grid=grid, block=block,
                            shared_bytes=shared_bytes, args=described)
        return self

    def allow_dynamic_shared(self, nbytes):
        pass


class Module:
    def __init__(self, recorder, path):
        self.recorder, self.path = recorder, Path(path).name

    def kernel(self, name):
        return Kernel(self.recorder, self.path, name)


class SpawnKernel:
    def __init__(self, recorder, path):
        self.recorder, self.path = recorder, Path(path)
        self.manifest = json.loads(self.path.with_suffix('.json').read_text())
        self.source = self.path.stem
        parts = self.path.parts
        self.relative = '/'.join(parts[parts.index('spawn') + 1:])  # under gpu/build/spawn

    def launch(self, grid=None, block=None, *, stream=None, **values):
        from gpu.spawn.launch import launch_size
        params = self.manifest['params']
        missing = {p['name'] for p in params} ^ set(values)
        if missing:
            raise TypeError(f'{self.source}: arguments do not match parameters: {sorted(missing)}')
        args = []
        for p in params:
            v = values[p['name']]
            if p['kind'] == 'scalar':
                if p['type'] == 'f32':
                    f = float(np.float32(v))
                    args.append({'name': p['name'], 'f32': f, 'bits': int(np.float32(v).view(np.uint32))})
                else:
                    args.append({'name': p['name'], p['type']: int(v)})
            else:
                args.append({'name': p['name'], 'kind': p['kind'], 'tensor': v.describe()})
        if grid is None:
            launch = self.manifest.get('launch')
            grid = [launch_size(s, values) for s in launch['grid']]
            block = launch_size(launch['block'], values)
        self.recorder.log('launch', path='spawn', kernel=self.source, ptx=self.relative, entry=self.manifest['entry'],
                            maxnreg=self.manifest.get('maxnreg'), grid=list(grid), block=block,
                            shared_bytes=self.manifest.get('dynamic_shared_bytes', 0), args=args)
        return self


class HostBuffer:
    def __init__(self, nbytes):
        self.nbytes = nbytes

    def read(self, offset=0, nbytes=None):
        return bytes(self.nbytes - offset if nbytes is None else nbytes)


class Event:
    def record(self, stream=None):
        return self

    def synchronize(self):
        pass


class Stream:
    def __init__(self, recorder):
        self.recorder = recorder

    @contextlib.contextmanager
    def capture(self, mode='thread_local'):
        self.recorder.capturing = True
        self.recorder.log('capture_begin')
        try:
            yield Graph(self.recorder)
        finally:
            self.recorder.capturing = False
            self.recorder.log('capture_end')

    def synchronize(self):
        pass


class Graph:
    def __init__(self, recorder):
        self.recorder = recorder

    def launch(self, stream=None):
        self.recorder.log('graph_launch')

    def close(self):
        pass


class Recorder:
    """The context ResidentGLM is given."""
    compute_capability = (9, 0)

    def __init__(self):
        self.allocations, self.events, self.capturing = [], [], False

    def log(self, kind, **fields):
        self.events.append({'event': kind, **fields})

    def event(self, *, timing=True):
        return Event()

    def tensor(self, shape, dtype='float32', data=None):
        if self.capturing:
            raise RuntimeError('allocation while capturing')
        shape = tuple(int(s) for s in shape)
        allocation = Allocation(self, int(np.prod(shape)) * _SIZES[dtype], dtype, shape)
        t = Tensor(self, allocation, shape, dtype)
        self.log('alloc', alloc=allocation.id, shape=list(shape), dtype=dtype, nbytes=allocation.nbytes)
        if data is not None:
            t.upload(data)
        return t

    def load_ptx(self, path):
        return Module(self, path)

    def spawn_kernel(self, path):
        return SpawnKernel(self, path)

    def stream(self):
        return Stream(self)

    def host_buffer(self, nbytes):
        return HostBuffer(nbytes)

    def close(self):
        pass


def name_allocations(resident, recorder):
    """Each allocation's name: the ResidentGLM attribute (or _weights / _device key) that holds its root."""
    names = {}

    def visit(value, name):
        if isinstance(value, Tensor):
            if value.offset == 0 and value.allocation.id not in names:
                names[value.allocation.id] = name
        elif isinstance(value, (list, tuple)):
            for i, v in enumerate(value):
                visit(v, f'{name}[{i}]')
        elif isinstance(value, dict):
            for k, v in value.items():
                visit(v, f'{name}[{k}]' if not isinstance(k, str) or not name.startswith('w:') else f'{name}:{k}')

    for key, value in resident._weights.items():
        visit(value, 'w:' + key)
    for key, value in (resident._device or {}).items():
        visit(value, 'device.' + key)
    for key, value in vars(resident).items():
        if key in ('_weights', '_device', 'model', 'config', 'ctx'):
            continue
        visit(value, key)
    for allocation in recorder.allocations:
        allocation.name = names.get(allocation.id, f'unnamed#{allocation.id}')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--positions', default='5,3000', help='device_step positions to record (one graph key each)')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    from gpu.resident import ResidentGLM
    from gpu.tp_serve import OPTIONS, load_model
    model = load_model(args.checkpoint, args.layers)
    ctx = Recorder()
    resident = ResidentGLM(model, ctx=ctx, max_tokens=args.max_tokens, tp=None, **{**OPTIONS, **DECODE_OPTIONS})
    steps = []
    for position in [int(s) for s in args.positions.split(',')]:
        resident.position = position
        resident._device_position = None
        start = len(ctx.events)
        ctx.log('step_begin', position=position)
        resident.device_step(1)
        ctx.log('step_end', position=position)
        steps.append((position, start, len(ctx.events)))
    name_allocations(resident, ctx)
    out = {
        'options': {**OPTIONS, **DECODE_OPTIONS}, 'max_tokens': args.max_tokens, 'layers': args.layers,
        'allocations': [{'id': a.id, 'name': a.name, 'nbytes': a.nbytes, 'dtype': a.dtype, 'shape': list(a.shape),
                         'uploads': a.uploads} for a in ctx.allocations],
        'events': ctx.events,
    }
    Path(args.out).write_text(json.dumps(out, indent=None))
    launches = [e for e in ctx.events if e['event'] == 'launch']
    print(f'{len(ctx.allocations)} allocations, {len(launches)} launches, {len(ctx.events)} events')
    kinds = {}
    for e in launches:
        key = (e['path'], e['kernel'], bool(e.get('maxnreg')))
        kinds[key] = kinds.get(key, 0) + 1
    for (path, kernel, budget), n in sorted(kinds.items()):
        print(f'  {path:5} {kernel}{" (maxnreg)" if budget else ""}: {n}')


if __name__ == '__main__':
    main()
