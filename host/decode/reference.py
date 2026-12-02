#!/usr/bin/env python3
"""The Python host's side of host/decode's check (#71, step 3): the same prompt and steps as host/build/glm_decode, on
gpu/resident.py's ResidentGLM as gpu/tp_serve.py builds a rank (build_rank at one rank: OPTIONS and the README serve
command's decode options), each token one device_step.

    python host/decode/reference.py --checkpoint PROXY --layers 4 --prompt prompt.txt --generate 32 --out DIR

Writes DIR/tokens-py.txt (each step's position, input token and chosen token), logits-py.bin (the f32 logits of every
step from --logits-from on) and rope-py.bin (decode_inputs' table, as _device_setup uploads it).

--prefill-rows R prefills the prompt's tokens before its last with prefill_chunk, in chunks of up to R (as
ResidentSequenceModel feeds a prompt under the README serve command's prefill options), and starts the steps from its
last token, as glm_decode --prefill-rows does.
--ranks N runs a tensor-parallel job of N ranks as the README's server does (gpu/tp_serve.start: this process is rank 0
on GPU 0, ranks 1..N-1 are follower processes, one-shot sums), every rank running each call. The logits written are rank
0's vocabulary rows (logits_local), as glm_decode --rank 0 writes them.
--time W,N then replays the last step's graph W times untimed and N times timed, as glm_decode --time does: CUDA events
recorded on ResidentGLM's stream just before and after each graph launch, the end waited for before the next. It writes
DIR/timing-py.txt, one replay's device time in ms a line. One GPU's step time, for diagnosis, not a served number.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from host.decode.record_launches import DECODE_OPTIONS, PREFILL_OPTIONS  # noqa: E402


def time_replays(resident, warm, n):
    """glm_decode's Engine::time_replays on ResidentGLM: the device time of n replays of the current step's graph after warm
    untimed ones, in ms (float32, as cuEventElapsedTime gives it). Each is one device step from the token the step before
    chose; the position moves on by warm + n."""
    position = resident.position
    short = position + 1 <= resident.index_topk
    key = ('device', short)
    if key not in resident._graphs or resident._device_position != position:
        raise RuntimeError('a timing run must follow a step of a captured graph')
    if position + warm + n > resident.max_tokens or (short and position + warm + n > resident.index_topk):
        raise ValueError("a timing run past its graph's positions or max_tokens")
    graph, stream = resident._graphs[key], resident.stream
    start, end = resident.ctx.event(), resident.ctx.event()
    times = []
    for r in range(warm + n):
        start.record(stream)
        graph.launch(stream)
        end.record(stream)
        end.synchronize()
        ms = float(np.float32(start.elapsed_ms(end)))
        if r >= warm:
            times.append(ms)
    resident.position = position + warm + n
    resident._device_position = resident.position
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--prompt', required=True, help='a file of decimal token ids')
    p.add_argument('--generate', type=int, default=32)
    p.add_argument('--logits-from', type=int, default=0)
    p.add_argument('--out', required=True)
    p.add_argument('--time', default=None, help='W,N: W untimed and N timed replays of the last step\'s graph')
    p.add_argument('--prefill-rows', type=int, default=0,
                   help="prefill all but the prompt's last token in chunks of up to R (prefill_chunk), then step from it")
    p.add_argument('--ranks', type=int, default=1, help='a tensor-parallel job of N ranks (gpu/tp_serve.start)')
    p.add_argument('--prefill-attention', choices=('mha_tc', 'mla_tc'), default=PREFILL_OPTIONS['prefill_attention'],
                   help="prefill_attention: 'mla_tc' runs the attention past index_topk in the absorbed form")
    p.add_argument('--prefill-wk', choices=('fp8', 'bf16'), default=PREFILL_OPTIONS.get('prefill_wk', 'fp8'),
                   help="prefill_wk: 'bf16' runs the indexer's wk as SGLang does, on its bfloat16 dequant (#90)")
    args = p.parse_args()
    from gpu.tp_serve import build_rank, load_model, start
    prompt = [int(t) for t in Path(args.prompt).read_text().split()]
    options = dict(DECODE_OPTIONS)
    if args.prefill_rows:
        options.update(PREFILL_OPTIONS, prefill_rows=args.prefill_rows, prefill_attention=args.prefill_attention,
                       prefill_wk=args.prefill_wk)
    if args.ranks > 1:
        if args.time:
            raise SystemExit('--time replays one rank\'s graph: a job of several ranks is timed end to end on the 8 GPUs')
        _model, resident = start(args.checkpoint, args.ranks, args.max_tokens, one_shot=True, layers=args.layers,
                                 options=options)
        logits_of = lambda: resident.resident.logits_local.download()
    else:
        model = load_model(args.checkpoint, args.layers)
        resident, _tp = build_rank(model, 0, 1, args.max_tokens, options=options)
        logits_of = lambda: resident.logits.download()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines, logits = [], []
    last = None
    first = 0
    if args.prefill_rows and len(prompt) > 1:
        first = len(prompt) - 1
        for start in range(0, first, args.prefill_rows):
            resident.prefill_chunk(prompt[start:min(start + args.prefill_rows, first)])
    for step in range(first, len(prompt) + args.generate):
        given = prompt[step] if step < len(prompt) else None
        ticket = resident.device_step(given)
        chosen = resident.device_token(ticket)
        lines.append(f'{step} {given if given is not None else last} {chosen}')
        if step >= args.logits_from:
            logits.append(logits_of())
        last = chosen
    if args.time:
        warm, n = (int(v) for v in args.time.split(','))
        times = time_replays(resident, warm, n)
        (out / 'timing-py.txt').write_text(''.join(f'{t!r}\n' for t in times))
        s = sorted(times)
        print(f'reference: {n} graph replays from position {resident.position - n} after {warm} untimed: median {s[n // 2]!r} ms, '
              f'fastest {s[0]!r}, slowest {s[-1]!r} (one GPU, for diagnosis; not a served number)')
    (out / 'tokens-py.txt').write_text('\n'.join(lines) + '\n')
    (out / 'logits-py.bin').write_bytes(b''.join(logits))
    (out / 'rope-py.bin').write_bytes(resident._device['positions'].download())
    print(f'reference: {len(lines)} steps, replays {resident.replays}')
    resident.close()


if __name__ == '__main__':
    main()
