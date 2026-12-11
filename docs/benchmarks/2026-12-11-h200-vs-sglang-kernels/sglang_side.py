"""SGLang's side: SGLang 0.5.22's own code for the same ops on cases.py's inputs, for M = 1, 2, 4, 8, 16 tokens.

  MoE: sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe.fused_moe, the Triton fused-MoE path SGLang serves
  GLM-5.3 with at TP8 on H200 (no expert parallelism), its shared expert fused as expert 256 (E = 257, the
  "E=257,N=256,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128]" configs), routed_scaling_factor 2.5,
  w8a8 block FP8 (the tokens quantized to e4m3 a group of 128 inside it), as benchmark/kernels/fused_moe_triton/
  benchmark_sglang_fused_moe_triton.py calls it, with the top-k given (routing is not timed on either side).
  Dense Linears: sglang.srt.layers.quantization.fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback (what
  Fp8LinearMethod dispatches to on H200 by default: sglang_per_token_group_quant_fp8, then DeepGEMM's fp8_gemm_nt)
  and triton_w8a8_block_fp8_linear (the Triton fallback), on bf16 tokens.

Timing as ours.py: each op captured once in a CUDA graph (SGLang serves decode from CUDA graphs); a timed run is an
L2 flush (--flush read: a sum over 256 MB, L2 left clean; copy: a 512 MB copy, L2 left dirty), an event, the replay,
an event; the median of --repeats a round, --rounds rounds, the order reversed
every other round. The first eager run's outputs are saved (float32) for compare.py.

    python3 sglang_side.py --data DATA --config DIR_WITH_GLM_CONFIG --out OUT [--repeats 50 --rounds 5]"""
import argparse
import json
import statistics
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases  # noqa: E402



def setup(config_dir, port):
    """SGLang's global state as its kernel benchmarks set it up: server args, a one-rank process group, model parallel."""
    from sglang.srt.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    set_global_server_args_for_scheduler(ServerArgs(model_path=str(config_dir)))
    url = f'tcp://127.0.0.1:{port}'
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend='nccl', init_method=url, world_size=1, rank=0)
    init_distributed_environment(world_size=1, rank=0, distributed_init_method=url, local_rank=0, backend='nccl')
    try:
        from sglang.test.test_utils import publish_build_topology
        publish_build_topology()
    except ImportError:
        pass
    initialize_model_parallel()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True, help="a folder with GLM-5.3's config.json")
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=50)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--port', type=int, default=29517)
    p.add_argument('--only', help='comma-separated op names (moe, qkv_a, q_b, wq_b, o_proj)')
    p.add_argument('--ms', default='1,2,4,8,16', help='token counts')
    p.add_argument('--flush', choices=('read', 'copy'), default='read')
    a = p.parse_args()
    MS = tuple(int(v) for v in a.ms.split(','))
    a.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    torch.set_default_device('cuda')
    setup(a.config, a.port)
    import sglang
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.layers import deep_gemm_wrapper
    d, dev, f8 = a.data, 'cuda', torch.float8_e4m3fn
    T = lambda arr: torch.from_numpy(np.ascontiguousarray(arr)).to(dev)
    only = set(a.only.split(',')) if a.only else None
    ops, errors = [], []  # (op, impl, M, fn)

    if not only or 'moe' in only:
        w13 = T(np.concatenate([cases.load(d, 'moe_gate'), cases.load(d, 'moe_up')], axis=1)).view(f8)  # [257, 512, 6144]
        w13s = T(np.concatenate([cases.load(d, 'moe_gate_scales'), cases.load(d, 'moe_up_scales')], axis=1))  # [257, 4, 48]
        w2, w2s = T(cases.load(d, 'moe_down')).view(f8), T(cases.load(d, 'moe_down_scales'))  # [257, 6144, 256], [257, 48, 2]
        cfg = MoeRunnerConfig(num_experts=cases.EXPERTS, num_local_experts=cases.EXPERTS, hidden_size=cases.HIDDEN,
                              intermediate_size_per_partition=cases.INTER, top_k=cases.TOPK, num_fused_shared_experts=1,
                              params_dtype=torch.bfloat16, inplace=False, routed_scaling_factor=cases.SCALING)
        X, IDS, W = cases.load(d, 'x', False), cases.load(d, 'ids', False), cases.load(d, 'weights', False)
        for m in MS:
            x = T(X[:m]).to(torch.bfloat16)
            # fused_moe multiplies the weighted sum by routed_scaling_factor: weights / 2.5 give cases.py's sum
            topk = StandardTopKOutput(T(W[:m] / cases.SCALING).float(), T(IDS[:m]).int(),
                                      torch.zeros(m, cases.EXPERTS - 1, dtype=torch.float32))
            ops.append(('moe', 'sglang triton', m, lambda x=x, topk=topk: fused_moe(
                x, w13, w2, topk, cfg, use_fp8_w8a8=True, w1_scale=w13s, w2_scale=w2s, block_shape=[128, 128])))

    for name, (rows, cols, xin) in cases.DENSE.items():
        if only and name not in only:
            continue
        w, s = T(cases.load(d, name)).view(f8), T(cases.load(d, f'{name}_scales'))
        Xd = cases.load(d, xin, False)
        for m in MS:
            x = T(Xd[:m]).to(torch.bfloat16)
            ops.append((name, 'sglang deepgemm', m, lambda x=x, w=w, s=s:
                        fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(x, w, [128, 128], s)))
            ops.append((name, 'sglang triton', m, lambda x=x, w=w, s=s:
                        fp8_utils.triton_w8a8_block_fp8_linear(x, w, [128, 128], s)))

    graphs, kept = [], []
    for op, impl, m, fn in ops:
        try:
            for _ in range(3):  # Triton and DeepGEMM compile on first use
                y = fn()
            torch.cuda.synchronize()
            np.save(a.out / f'sglang-{op}-{impl.split()[-1]}-M{m}.npy', y.float().cpu().numpy())
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            torch.cuda.synchronize()
            graphs.append(g)
            kept.append((op, impl, m))
        except Exception as e:  # noqa: BLE001 - record and go on with the other ops
            errors.append(dict(op=op, impl=impl, M=m, error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-3000:]))
            print(f'FAILED {op} {impl} M={m}: {type(e).__name__}: {e}', flush=True)
            torch.cuda.synchronize()

    if a.flush == 'copy':
        fa = torch.zeros(128 << 20, dtype=torch.float32)
        fb = torch.empty_like(fa)
        flush = lambda: fb.copy_(fa)
    else:  # read 256 MB, write a scalar
        fa = torch.zeros(64 << 20, dtype=torch.float32)
        flush = lambda: fa.sum()

    def timed(g):
        evs = []
        for _ in range(a.repeats):
            flush()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            g.replay()
            e1.record()
            evs.append((e0, e1))
        torch.cuda.synchronize()
        return statistics.median(e0.elapsed_time(e1) * 1e3 for e0, e1 in evs)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()  # nsys --capture-range=cudaProfilerApi records the timed loop only
    rounds = [[] for _ in kept]
    for r in range(a.rounds):
        order = range(len(kept)) if r % 2 == 0 else range(len(kept) - 1, -1, -1)
        for i in order:
            rounds[i].append(timed(graphs[i]))
    torch.cuda.profiler.stop()
    res = [dict(op=op, impl=impl, M=m, us=statistics.median(rounds[i]), us_rounds=rounds[i]) for i, (op, impl, m) in enumerate(kept)]
    import triton
    info = dict(side='sglang', sglang=sglang.__version__, torch=torch.__version__, triton=triton.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), deepgemm=bool(deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM),
                flush=a.flush, repeats=a.repeats, rounds=a.rounds, results=res, errors=errors)
    (a.out / 'sglang.json').write_text(json.dumps(info, indent=1) + '\n')
    for x in res:
        print(f"{x['op']:7s} {x['impl']:16s} M={x['M']:2d} {x['us']:8.2f} us")
    print(f'{len(errors)} errors')


if __name__ == '__main__':
    main()
