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
# Its prefill options (prefill_chunk). prefill_sum='nccl' sums nothing at one rank.
PREFILL_OPTIONS = dict(prefill_rows=2048, prefill_gemm='cublaslt', prefill_sum='nccl', prefill_moe='grouped',
                       prefill_attention='mha_tc', prefill_wk='bf16')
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
        # An allocation's views at its own 2**40 bytes: an address names its allocation and offset (tensor maps).
        return ((self.allocation.id + 1) << 40) + self.offset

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


class PrefillRecorder(Recorder):
    """The context for prefill_chunk. It has no spawn_kernel: ResidentGLM takes that as a test context and scores the
    indexer with index_scores_rows, where a GPU takes gpu/index_chunk.py. record_libraries() makes the GPU path's
    kernels and library calls record instead."""
    spawn_kernel = None
    driver = None

    @contextlib.contextmanager
    def _activate(self):
        yield


def _address(pointer):
    """A recorded tensor's pointer as (allocation, offset)."""
    return (pointer >> 40) - 1, pointer & ((1 << 40) - 1)


class _LtHandle:
    """gpu.cublaslt.CublasLt on a recording context: no library."""

    def __init__(self, context, lib=None):
        self.context = context

    def close(self):
        pass


class _LtMatmul:
    """A gpu.cublaslt matmul: each call logged with its shape (the padded rows, n, k), its layout keywords, the shared
    workspace and its operands."""

    def __init__(self, kind, lt, m, n, k, workspace, layout):
        if workspace is None:
            raise ValueError('prefill_chunk shares one workspace between its matmuls')
        self.recorder, self.kind, self.n, self.k = lt.context, kind, n, k
        self.padded_m = -(-m // 4) * 4
        self.layout, self.workspace = layout, workspace

    def _log(self, **operands):
        self.recorder.log('matmul', type=self.kind, m=self.padded_m, n=self.n, k=self.k, layout=self.layout,
                          workspace=self.workspace.describe(),
                          operands={name: t.describe() for name, t in operands.items()})


class _Fp8BlockMatmul(_LtMatmul):
    def __init__(self, lt, m, n, k, *, out_dtype='float32', orientation='weights_a', workspace_bytes=32 << 20,
                 workspace=None):
        super().__init__('fp8_block', lt, m, n, k, workspace, {'out_dtype': out_dtype, 'orientation': orientation})

    def __call__(self, out, x_codes, x_scales, w_codes, w_scales, stream=None):
        self._log(out=out, x_codes=x_codes, x_scales=x_scales, w_codes=w_codes, w_scales=w_scales)
        return out


class _Bf16Matmul(_LtMatmul):
    def __init__(self, lt, m, n, k, *, workspace_bytes=32 << 20, workspace=None, **layout):
        super().__init__('bf16', lt, m, n, k, workspace, layout)

    def __call__(self, out, x, w, stream=None):
        self._log(out=out, x=x, w=w)
        return out


def record_libraries(recorder):
    """Point what ResidentGLM's GPU path imports at the recorder: gpu/spawn kernels (gpu/spawn/launch.py's
    SpawnKernel, which gpu/fp8_gemm.py and gpu/index_chunk.py use too), cuBLASLt (gpu/cublaslt.py) and tensor maps
    (gpu/runtime.py's encode_tensor_map_2d: each logged with its matrix and box, its 128 bytes zeros)."""
    import gpu.cublaslt
    import gpu.runtime
    import gpu.spawn.launch

    def encode(driver, address, rows, cols, row_stride, box_rows, box_cols, *, element_bytes=1, data_type=0,
               swizzle='128B', l2_promotion='256B'):
        alloc, offset = _address(address)
        recorder.log('tensor_map', alloc=alloc, offset=offset, rows=rows, cols=cols, row_stride=row_stride,
                     box_rows=box_rows, box_cols=box_cols, element_bytes=element_bytes, data_type=data_type,
                     swizzle=swizzle, l2_promotion=l2_promotion)
        return bytes(128)

    gpu.spawn.launch.SpawnKernel = SpawnKernel
    gpu.cublaslt.CublasLt = _LtHandle
    gpu.cublaslt.Fp8BlockMatmul = _Fp8BlockMatmul
    gpu.cublaslt.Bf16Matmul = _Bf16Matmul
    gpu.runtime.encode_tensor_map_2d = encode


class _Buffer:
    """A DeviceBuffer on the recorder (context.allocate, or another rank's memory as gpu.runtime.PeerBuffer maps it):
    one allocation of nbytes."""

    def __init__(self, recorder, nbytes):
        self.recorder, self.nbytes = recorder, int(nbytes)
        self.allocation = Allocation(recorder, self.nbytes, 'uint8', (self.nbytes,))
        recorder.log('alloc', alloc=self.allocation.id, shape=[self.nbytes], dtype='uint8', nbytes=self.nbytes)

    def upload(self, data):
        Tensor(self.recorder, self.allocation, (self.nbytes,), 'uint8').upload(data)

    def ipc_handle(self):
        return bytes(64)

    def close(self):
        pass


class Collective:
    """gpu.collective.Collective of rank `rank` of `ranks`: each call logged with its tensors, nothing moved."""

    def __init__(self, recorder, rank, ranks):
        self.recorder, self.rank, self.ranks = recorder, rank, ranks

    def all_gather(self, tensor, out, *, stream):
        self.recorder.log('collective', op='all_gather', input=tensor.describe(), output=out.describe())
        return out

    def all_reduce_sum(self, tensor, *, stream, out=None):
        out = tensor if out is None else out
        self.recorder.log('collective', op='all_reduce_sum', input=tensor.describe(), output=out.describe())
        return out

    def finish(self):
        pass


def record_peers(recorder):
    """gpu/tp.PeerSum on the recorder: its own allocation (context.allocate) and the other ranks' (PeerBuffer) are
    allocations, and its views (DeviceTensor) the recorder's tensors."""
    import gpu.runtime
    import gpu.tp
    recorder.allocate = lambda nbytes: _Buffer(recorder, nbytes)
    real = gpu.tp.handles_by_collective

    def handles_unlogged(*args, **kwargs):
        # The IPC handles' exchange of a PeerSum made mid-run (forward_many's, a row count): its upload and
        # all_gather are not steps' work, and glm_decode exchanges handles outside its log, as join does.
        exchange = real(*args, **kwargs)

        def quiet(handle):
            events = len(recorder.events)
            out = exchange(handle)
            del recorder.events[events:]
            return out
        return quiet
    gpu.tp.handles_by_collective = handles_unlogged
    gpu.runtime.PeerBuffer = lambda context, handle, nbytes: _Buffer(recorder, nbytes)
    gpu.runtime.DeviceTensor = lambda buffer, shape, dtype='float32', offset=0: Tensor(
        recorder, buffer.allocation, shape, dtype, offset)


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
                if isinstance(k, tuple):  # prefill_chunk's scratch: (name, width, dtype) as name:width:dtype
                    k = ':'.join(str(part) for part in k)
                visit(v, f'{name}[{k}]' if not isinstance(k, str) or not name.startswith('w:') else f'{name}:{k}')

    for key, value in resident._weights.items():
        visit(value, 'w:' + key)
    for key, value in (resident._device or {}).items():
        visit(value, 'device.' + key)
    for key, value in vars(resident).items():
        if key in ('_weights', '_device', 'model', 'config', 'ctx', '_grouped', '_tp_peers', '_tp_peers_many'):
            continue
        visit(value, key)
    peers = getattr(resident, '_tp_peers', None)  # gpu/tp.PeerSum: each rank's allocation by its data view
    if peers is not None:
        for key, value in vars(peers).items():
            visit(value, f'_tp_peers.{key}')
    for count, many in resident.__dict__.get('_tp_peers_many', {}).items():  # forward_many's PeerSum a row count
        for key, value in vars(many).items():
            visit(value, f'_tp_peers_many[{count}].{key}')
    grouped = getattr(resident, '_grouped', None)  # gpu/fp8_gemm.py's FP8GroupedGEMM: named by what it was made for
    if grouped is not None:
        named = lambda pointer: names.get(_address(pointer)[0], 'unnamed')
        for dtype, t in grouped._dummy.items():
            visit(t, f'_grouped.dummy[{dtype}]')
        for (tiles, tiles_max), t in grouped._ranges.items():
            visit(t, f'_grouped.ranges[{named(tiles)}:{tiles_max}]')
        for (a, b, rows, n, k, experts), t in grouped._maps.items():
            visit(t, f'_grouped.maps[{named(a)}:{named(b)}:{rows}:{n}:{k}:{experts}]')
    for allocation in recorder.allocations:
        allocation.name = names.get(allocation.id, f'unnamed#{allocation.id}')


# glm_decode --mtp's verify step (#16): the attention kernels and each Linear once for all its tokens (the Linears with
# the decode step's bits), and the routed experts grouped.
MTP_OPTIONS = dict(mtp=True, many_attention='rows', many_moe='grouped', many_linear='rows')


def record_mtp(resident, ctx, prompt, drafts, rounds, accept, generate=None):
    """--mtp: MTP speculative greedy decoding of the prompt as a greedy request of glm-vx-serve --mtp and
    glm_decode --mtp run it (gpu/resident.ResidentSequenceModel with mtp_drafts, gpu/speculative.PromptRows and
    Speculator, #16):
    - each prefill_chunk of the prompt but its last token, with the MTP layer's rows for it;
    - the last prompt token as a decode step, then its final hidden state downloaded (the server's forward(
      logits='greedy'), recorded as device_step, the same kernels on the same inputs: glm_decode's Engine::step);
    - then Speculator steps, the first one making the speculator (the server's first V): `rounds` steps of up to
      `drafts` drafts, or with `generate` (the request's max_tokens) steps until that many tokens, each with what
      is left as its budget (a step drafts at most budget - 1). A step is the drafts, a verify step and the
      accepted drafts' MTP rows, from the token the step before chose.
    The recorder reads zeros, so every draft agrees with its verified token; accept (if given) makes each step
    accept that many instead."""
    from gpu import speculative
    if accept is not None:
        real = speculative.draft_and_verify

        def forced(*args, **kwargs):
            got, verified, hiddens = real(*args, **kwargs)
            if accept < len(got):
                got = list(got)
                got[accept] = verified[accept] + 1
            return got, verified, hiddens
        speculative.draft_and_verify = forced
    rows, size = speculative.PromptRows(resident), resident.prefill_rows
    for start in range(0, len(prompt) - 1, size):
        chunk = prompt[start:min(start + size, len(prompt) - 1)]
        ctx.log('chunk_begin', start=start, count=len(chunk))
        resident.prefill_chunk(chunk)
        rows.chunk(chunk)
        ctx.log('chunk_end', start=start, count=len(chunk))
    ctx.log('phase_begin', label=f'last {resident.position}')
    resident.device_step(prompt[-1])
    rows.token(prompt[-1], np.frombuffer(resident.norm.download(), dtype=np.float32).copy())
    ctx.log('phase_end')
    token, spec, emitted, done = 0, None, 1, 0
    while (done < rounds) if generate is None else (emitted < generate):
        ctx.log('phase_begin', label=f'round {resident.position}')
        if spec is None:
            spec = rows.speculator(drafts)
        got = spec.step(token, drafts + 1 if generate is None else generate - emitted)
        token, emitted, done = got[-1], emitted + len(got), done + 1
        ctx.log('phase_end')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--positions', default='5,3000', help='device_step positions to record (one graph key each)')
    p.add_argument('--prompt', help='a file of decimal token ids: record its prefill instead (prefill_chunk over all '
                                    'but the last token, in chunks of --prefill-rows, as ResidentSequenceModel feeds '
                                    'them), then a device_step of the last token and one from the token it chose')
    p.add_argument('--prefill-rows', type=int, default=PREFILL_OPTIONS['prefill_rows'])
    p.add_argument('--prefill-attention', choices=('mha_tc', 'mla_tc'), default=PREFILL_OPTIONS['prefill_attention'],
                   help="prefill_attention: 'mla_tc' runs the attention past index_topk in the absorbed form")
    p.add_argument('--prefill-wk', choices=('fp8', 'bf16'), default=PREFILL_OPTIONS.get('prefill_wk', 'fp8'),
                   help="prefill_wk: 'bf16' runs the indexer's wk as SGLang does, on its bfloat16 dequant (#90)")
    p.add_argument('--moe-mma', choices=('f16', 'vx16'), default='f16',
                   help="moe_mma: 'vx16' runs the decode step's MoE down projection as a plain Vx matmul "
                        "(fp8_moe_vxmm16_down_at), as glm_decode --moe-mma vx16")
    p.add_argument('--mtp', type=int, default=0,
                   help='with --prompt: MTP speculative greedy decoding with this many drafts a round (record_mtp)')
    p.add_argument('--rounds', type=int, default=3, help='with --mtp: the rounds after the prompt')
    p.add_argument('--accept', type=int, help='with --mtp: the drafts each round accepts (default: all)')
    p.add_argument('--many-moe', choices=['grouped', 'rows'], default='grouped',
                   help="with --mtp: the verify step's routed experts (glm_decode --mtp-moe)")
    p.add_argument('--many-linear', choices=['tokens', 'rows'], default='rows',
                   help="with --mtp: the verify step's Linears (glm_decode --mtp-linear)")
    p.add_argument('--generate', type=int, help="with --mtp: steps until this many tokens (a request's max_tokens), "
                                                 'each drafting at most what is left - 1, in place of --rounds')
    p.add_argument('--rank', type=int, default=0, help='with --ranks: this rank of a tensor-parallel job')
    p.add_argument('--ranks', type=int, default=1,
                   help="the job's ranks, as gpu/tp_serve.build_rank makes them (the README's one-shot sums)")
    p.add_argument('--out', required=True)
    args = p.parse_args()
    from gpu.resident import ResidentGLM
    from gpu.tp_serve import OPTIONS, load_model
    # --mtp: the checkpoint's own config (validation/write_proxy --mtp keeps its MTP layer; proxy_config drops it)
    model = load_model(args.checkpoint, None if args.mtp else args.layers)
    options = {**OPTIONS, **DECODE_OPTIONS}
    if args.moe_mma == 'vx16':
        options['moe_mma'] = 'vx16'
    if args.mtp and not args.prompt:
        raise SystemExit('--mtp needs --prompt')
    if args.mtp:
        options.update(MTP_OPTIONS, many_moe=args.many_moe, many_linear=args.many_linear)
    if args.prompt:
        options.update(PREFILL_OPTIONS, prefill_rows=args.prefill_rows, prefill_attention=args.prefill_attention,
                       prefill_wk=args.prefill_wk)
        ctx = PrefillRecorder()
        record_libraries(ctx)
    else:
        ctx = Recorder()
    tp = None
    if args.ranks > 1:
        from gpu.tp import TensorParallel
        record_peers(ctx)
        tp = TensorParallel(args.rank, args.ranks, Collective(ctx, args.rank, args.ranks), one_shot=True)
    resident = ResidentGLM(model, ctx=ctx, max_tokens=args.max_tokens, tp=tp, **options)
    if args.prompt:
        prompt = [int(t) for t in Path(args.prompt).read_text().split()]
        if len(prompt) < (1 if args.mtp else 2):
            raise SystemExit('a prefill needs a prompt of at least 2 tokens (--mtp: 1)')
    if args.prompt and args.mtp:
        record_mtp(resident, ctx, prompt, args.mtp, args.rounds, args.accept, args.generate)
    elif args.prompt:
        rows = resident.prefill_rows
        for start in range(0, len(prompt) - 1, rows):
            chunk = prompt[start:min(start + rows, len(prompt) - 1)]
            ctx.log('chunk_begin', start=start, count=len(chunk))
            resident.prefill_chunk(chunk)
            ctx.log('chunk_end', start=start, count=len(chunk))
        for given in (prompt[-1], None):
            position = resident.position
            ctx.log('step_begin', position=position)
            resident.device_step(given)
            ctx.log('step_end', position=position)
    else:
        for position in [int(s) for s in args.positions.split(',')]:
            resident.position = position
            resident._device_position = None
            ctx.log('step_begin', position=position)
            resident.device_step(1)
            ctx.log('step_end', position=position)
    name_allocations(resident, ctx)
    out = {
        'options': options, 'max_tokens': args.max_tokens, 'layers': args.layers, 'rank': args.rank,
        'ranks': args.ranks,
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
    matmuls = {}
    for e in ctx.events:
        if e['event'] == 'matmul':
            key = (e['type'], e['m'], e['n'], e['k'])
            matmuls[key] = matmuls.get(key, 0) + 1
    for (kind, m, n, k), count in sorted(matmuls.items()):
        print(f'  cuBLASLt {kind} m={m} n={n} k={k}: {count}')
    collectives = {}
    for e in ctx.events:
        if e['event'] == 'collective':
            collectives[e['op']] = collectives.get(e['op'], 0) + 1
    for op, count in sorted(collectives.items()):
        print(f'  collective {op}: {count}')
    maps = sum(e['event'] == 'tensor_map' for e in ctx.events)
    if maps:
        print(f'  tensor maps: {maps}')


if __name__ == '__main__':
    main()
