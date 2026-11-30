#!/usr/bin/env python3
"""The Python host's side of host/decode's check (#71, step 3): the same prompt and steps as host/build/glm_decode, on
gpu/resident.py's ResidentGLM as gpu/tp_serve.py builds a rank (build_rank at one rank: OPTIONS and the README serve
command's decode options), each token one device_step.

    python host/decode/reference.py --checkpoint PROXY --layers 4 --prompt prompt.txt --generate 32 --out DIR

Writes DIR/tokens-py.txt (each step's position, input token and chosen token), logits-py.bin (the f32 logits of every
step from --logits-from on) and rope-py.bin (decode_inputs' table, as _device_setup uploads it).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from host.decode.record_launches import DECODE_OPTIONS  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--prompt', required=True, help='a file of decimal token ids')
    p.add_argument('--generate', type=int, default=32)
    p.add_argument('--logits-from', type=int, default=0)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    from gpu.tp_serve import build_rank, load_model
    prompt = [int(t) for t in Path(args.prompt).read_text().split()]
    model = load_model(args.checkpoint, args.layers)
    resident, _tp = build_rank(model, 0, 1, args.max_tokens, options=DECODE_OPTIONS)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines, logits = [], []
    last = None
    for step in range(len(prompt) + args.generate):
        given = prompt[step] if step < len(prompt) else None
        ticket = resident.device_step(given)
        chosen = resident.device_token(ticket)
        lines.append(f'{step} {given if given is not None else last} {chosen}')
        if step >= args.logits_from:
            logits.append(resident.logits.download())
        last = chosen
    (out / 'tokens-py.txt').write_text('\n'.join(lines) + '\n')
    (out / 'logits-py.bin').write_bytes(b''.join(logits))
    (out / 'rope-py.bin').write_bytes(resident._device['positions'].download())
    print(f'reference: {len(lines)} steps, replays {resident.replays}')
    resident.close()


if __name__ == '__main__':
    main()
