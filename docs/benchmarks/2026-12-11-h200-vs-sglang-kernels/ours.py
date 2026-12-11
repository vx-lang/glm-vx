"""glm-vx's side: the decode kernels of a TP8 rank of GLM-5.3 on cases.py's inputs, for M = 1, 2, 4, 8, 16 tokens.

  MoE (routed experts + the shared one), a token at a time, as glm-vx's decode step runs it (ResidentGLM / glm_decode
  experts_on): fp8_moe_cvt_gate_up (gate and up of the token's 9 experts, SwiGLU fused, x in f32) then the down
  projection with the routing weights' sum fused, either fp8_moe_mma16_down_at (served by default; mma.sync in
  inline PTX) or fp8_moe_vxmm16_down_at (--moe-mma vx16; plain Vx). M tokens are M such pairs (2M launches).
  Dense Linears: fp8_matvec_cvt_tiles (q_b, wq_b, o_proj) and fp8_matvec_cvt_tiles3 (q_a and kv_a in one launch)
  for one token; their _m4 kernels (each weight word decoded once for up to 4 tokens) for 2-4 tokens, one launch a
  slab of 4 above that (MTP verify's fp8_many / qkv_a_many).

Each op is captured once in a CUDA graph; a timed run is an L2 flush, an event, the graph replay, an event. The flush
(--flush) is 'read' (default): a matvec over a 256 MB dummy matrix, which leaves L2 full of clean unrelated lines, as
a decode step's earlier weight reads do; or 'copy': a 512 MB copy, which leaves L2 full of dirty lines that the
timed kernels then share DRAM bandwidth with as they are written back (validation/moe_profile.py's flush). The median of --repeats runs is a round; --rounds rounds, the ops' order reversed every other
round. The first (uncaptured) run's outputs are saved for compare.py.

    python3 ours.py --data DATA --spawn BUILD/spawn --out OUT [--repeats 50 --rounds 5]"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases  # noqa: E402



def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--spawn', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=50)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--only', help='comma-separated op names (moe, qkv_a, q_b, wq_b, o_proj)')
    p.add_argument('--ms', default='1,2,4,8,16', help='token counts')
    p.add_argument('--flush', choices=('read', 'copy'), default='read')
    a = p.parse_args()
    MS = tuple(int(v) for v in a.ms.split(','))
    sys.path.insert(0, str(HERE.parents[2]))  # the repo root: gpu.runtime, gpu.spawn.launch
    from gpu.runtime import CUDAContext
    from gpu.spawn.launch import SpawnKernel
    a.out.mkdir(parents=True, exist_ok=True)
    ctx = CUDAContext(minimum_compute_capability=(9, 0))
    stream = ctx.stream()
    K = lambda name: SpawnKernel(ctx, a.spawn / f'{name}.ptx')
    up = lambda arr, dtype: ctx.tensor((np.asarray(arr).size,), dtype, np.ascontiguousarray(arr).tobytes())
    copy_k = K('copy')
    if a.flush == 'copy':
        n_flush = 128 << 20
        fa, fb = ctx.tensor((n_flush,), 'float32'), ctx.tensor((n_flush,), 'float32')
        flush = lambda: copy_k.launch(stream=stream, out=fa, x=fb, n=n_flush)
    else:  # read 256 MB of zero codes, write 128 KB
        fr, fc = 32768, 8192
        fw = ctx.tensor((fr * fc // 4,), 'uint32', bytes(fr * fc))
        fs = ctx.tensor((fr // 128 * fc // 128,), 'float32', np.ones(fr // 128 * fc // 128, np.float32).tobytes())
        fx, fo = ctx.tensor((fc,), 'float32', np.ones(fc, np.float32).tobytes()), ctx.tensor((fr,), 'float32')
        flush_k = K('fp8_matvec_cvt_tiles')
        flush = lambda: flush_k.launch(stream=stream, out=fo, weight=fw, scales=fs, x=fx, rows=fr, cols=fc)
    d = a.data
    only = set(a.only.split(',')) if a.only else None
    ops = []  # (op, impl, M, graph, launches, read outputs)

    # ---- MoE ------------------------------------------------------------------------------------------------------
    if not only or 'moe' in only:
        gu, mma16, vx16 = K('fp8_moe_cvt_gate_up'), K('moe_mma/fp8_moe_mma16_down_at'), K('moe_mma/fp8_moe_vxmm16_down_at')
        E, H, I, T = cases.EXPERTS, cases.HIDDEN, cases.INTER, cases.TOPK
        gate = up(cases.load(d, 'moe_gate').view(np.uint32), 'uint32')
        upw = up(cases.load(d, 'moe_up').view(np.uint32), 'uint32')
        down = up(cases.load(d, 'moe_down').view(np.uint32), 'uint32')
        tiles = down.view((E * H // 16, 16, I), 'uint8')  # the same bytes as [tiles, 16, 256] for vxmm16
        gs, us, ds = (up(cases.load(d, n, False).ravel(), 'float32') for n in ('moe_gate_scales', 'moe_up_scales', 'moe_down_scales'))
        X, IDS, W = cases.load(d, 'x', False), cases.load(d, 'ids', False), cases.load(d, 'weights', False)
        xs = [up(X[t], 'float32') for t in range(cases.MMAX)]
        ids = [up(IDS[t], 'int32') for t in range(cases.MMAX)]
        ws = [up(W[t], 'float32') for t in range(cases.MMAX)]
        acts = [ctx.tensor((T * I,), 'float32') for _ in range(cases.MMAX)]
        for impl, dk, dw in (('glm-vx mma16', mma16, down), ('glm-vx vx16', vx16, tiles)):
            for m in MS:
                outs = [ctx.tensor((H,), 'float32') for _ in range(m)]

                def run(m=m, outs=outs, dk=dk, dw=dw):
                    for t in range(m):
                        gu.launch(stream=stream, act=acts[t], gate=gate, gate_scales=gs, up=upw, up_scales=us, x=xs[t],
                                  ids=ids[t], k=T, experts=E, inter=I, up_row=0, stride=I, cols=H)
                        dk.launch(stream=stream, out=outs[t], down=dw, scales=ds, act=acts[t], weights=ws[t], ids=ids[t],
                                  k=T, experts=E, rows=H, cols=I)
                ops.append(('moe', impl, m, run, 2 * m, lambda outs=outs: np.stack([np.frombuffer(o.download(), np.float32) for o in outs])))

    # ---- dense Linears ---------------------------------------------------------------------------------------------
    tiles_k, tiles3_k, m4_k, m43_k = K('fp8_matvec_cvt_tiles'), K('fp8_matvec_cvt_tiles3'), K('fp8_matvec_cvt_tiles_m4'), K('fp8_matvec_cvt_tiles3_m4')
    for name, (rows, cols, xin) in cases.DENSE.items():
        if only and name not in only:
            continue
        codes, sc = cases.load(d, name, False), cases.load(d, f'{name}_scales', False)
        Xd = cases.load(d, xin, False)
        if name == 'qkv_a':
            qa, kva = cases.QA_ROWS, rows - cases.QA_ROWS
            wa, wb = up(codes[:qa].view(np.uint32), 'uint32'), up(codes[qa:].view(np.uint32), 'uint32')
            sa, sb = up(sc[:qa // 128].ravel(), 'float32'), up(sc[qa // 128:].ravel(), 'float32')
        else:
            w, s = up(codes.view(np.uint32), 'uint32'), up(sc.ravel(), 'float32')
        for m in MS:
            slabs = [(f, min(4, m - f)) for f in range(0, m, 4)]
            if m == 1:
                x1 = up(Xd[0], 'float32')
                if name == 'qkv_a':
                    out = ctx.tensor((rows + 128,), 'float32')

                    def run(out=out, x1=x1, cols=cols):
                        tiles3_k.launch(stream=stream, out=out, weight_a=wa, scales_a=sa, rows_a=qa, weight_b=wb, scales_b=sb,
                                        rows_b=kva, weight_c=wb, scales_c=sb, rows_c=0, x=x1, cols=cols)
                    read = lambda out=out, rows=rows: np.frombuffer(out.download(), np.float32)[None, :rows]
                    impl = 'glm-vx tiles3'
                else:
                    out = ctx.tensor((rows,), 'float32')

                    def run(out=out, x1=x1, w=w, s=s, rows=rows, cols=cols):
                        tiles_k.launch(stream=stream, out=out, weight=w, scales=s, x=x1, rows=rows, cols=cols)
                    read = lambda out=out: np.frombuffer(out.download(), np.float32)[None]
                    impl = 'glm-vx tiles'
                ops.append((name, impl, 1, run, 1, read))
                continue
            xsl = [up(Xd[f:f + n].ravel(), 'float32') for f, n in slabs]
            if name == 'qkv_a':
                oa = [ctx.tensor((n, qa), 'float32') for _, n in slabs]
                ob = [ctx.tensor((n, kva), 'float32') for _, n in slabs]
                oc = [ctx.tensor((n, qa), 'float32') for _, n in slabs]  # wk's out, rows_c = 0: not written

                def run(oa=oa, ob=ob, oc=oc, xsl=xsl, slabs=slabs, cols=cols):
                    for i, (_, n) in enumerate(slabs):
                        m43_k.launch(stream=stream, out_a=oa[i], out_b=ob[i], out_c=oc[i], weight_a=wa, scales_a=sa, rows_a=qa,
                                     weight_b=wb, scales_b=sb, rows_b=kva, weight_c=wb, scales_c=sb, rows_c=0, x=xsl[i],
                                     cols=cols, m=n)
                read = lambda oa=oa, ob=ob, slabs=slabs: np.concatenate(
                    [np.concatenate([np.frombuffer(oa[i].download(), np.float32).reshape(n, qa),
                                     np.frombuffer(ob[i].download(), np.float32).reshape(n, kva)], 1) for i, (_, n) in enumerate(slabs)])
                impl = 'glm-vx tiles3_m4'
            else:
                os_ = [ctx.tensor((n, rows), 'float32') for _, n in slabs]

                def run(os_=os_, xsl=xsl, slabs=slabs, w=w, s=s, rows=rows, cols=cols):
                    for i, (_, n) in enumerate(slabs):
                        m4_k.launch(stream=stream, out=os_[i], weight=w, scales=s, x=xsl[i], rows=rows, cols=cols, m=n)
                read = lambda os_=os_, slabs=slabs, rows=rows: np.concatenate(
                    [np.frombuffer(os_[i].download(), np.float32).reshape(n, rows) for i, (_, n) in enumerate(slabs)])
                impl = 'glm-vx tiles_m4'
            ops.append((name, impl, m, run, len(slabs), read))

    # ---- run, save the outputs, capture ----------------------------------------------------------------------------
    graphs = []
    for op, impl, m, run, launches, read in ops:
        run()
        stream.synchronize()
        np.save(a.out / f'ours-{op}-{impl.split()[-1]}-M{m}.npy', read())
        with stream.capture() as g:
            run()
        graphs.append(g)

    def timed(g):
        ts = []
        for _ in range(a.repeats):
            flush()
            e0 = ctx.event()
            e0.record(stream)
            g.launch(stream)
            e1 = ctx.event()
            e1.record(stream)
            ts.append(e0.elapsed_ms(e1) * 1e3)
        return statistics.median(ts)
    import ctypes
    with ctx._activate():  # nsys --capture-range=cudaProfilerApi records the timed loop only
        ctypes.CDLL('libcuda.so.1').cuProfilerStart()
    rounds = [[] for _ in ops]
    for r in range(a.rounds):
        order = range(len(ops)) if r % 2 == 0 else range(len(ops) - 1, -1, -1)
        for i in order:
            rounds[i].append(timed(graphs[i]))
    with ctx._activate():
        ctypes.CDLL('libcuda.so.1').cuProfilerStop()
    res = [dict(op=op, impl=impl, M=m, launches=launches, us=statistics.median(rounds[i]), us_rounds=rounds[i])
           for i, (op, impl, m, _, launches, _) in enumerate(ops)]
    info = dict(side='glm-vx', gpu=ctx.name, driver=ctx.driver_version, flush=a.flush, repeats=a.repeats, rounds=a.rounds,
                results=res)
    (a.out / 'ours.json').write_text(json.dumps(info, indent=1) + '\n')
    for x in res:
        print(f"{x['op']:7s} {x['impl']:18s} M={x['M']:2d} {x['us']:8.2f} us  launches {x['launches']}")
    ctx.close()


if __name__ == '__main__':
    main()
