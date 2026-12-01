"""The GPU check of glm-vx-serve (#71, steps 5 and 6): the same requests to two running servers, the Python engine
(python -m glm_vx.server --backend vx-gpu-resident --front ...) and glm-vx-serve, and their tokens compared.

    python host/serve/compare_serve.py --py PORT --vx PORT --prompt short.txt --prompt long.txt [--out DIR]

Each prompt file holds decimal token ids. For each prompt: a greedy request (JSON reply), the same one streamed, and
sampled ones (temperatures and seeds below). The token ids must be the same; the replies' texts too when the front
ends have a tokenizer. Exit status 0 when every reply is the same. With --out, each server's replies as JSON.
"""
import argparse
import http.client
import json
import sys
from pathlib import Path

SAMPLED = [(0.7, 1), (1.0, 12345), (1.3, 2**63)]


def post(port, body, timeout=600):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    c.request('POST', '/v1/completions', json.dumps(body), {'Content-Type': 'application/json'})
    r = c.getresponse()
    data = r.read()
    c.close()
    if body.get('stream'):
        events = [json.loads(line[6:]) for line in data.decode().split('\n') if line.startswith('data: {')]
        ids = [i for e in events[:-1] for i in e['choices'][0].get('token_ids', [])]
        return r.status, {'token_ids': ids, 'last': events[-1]['choices'][0] if events else None}
    reply = json.loads(data)
    return r.status, reply['choices'][0] if r.status == 200 else reply


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--py', type=int, required=True, help="the Python engine's port")
    p.add_argument('--vx', type=int, required=True, help="glm-vx-serve's port")
    p.add_argument('--prompt', action='append', required=True, help='a file of decimal token ids')
    p.add_argument('--generate', type=int, default=32)
    p.add_argument('--out')
    args = p.parse_args(argv)
    bodies = []
    for name in args.prompt:
        ids = [int(t) for t in Path(name).read_text().split()]
        bodies.append({'prompt': ids, 'max_tokens': args.generate, 'ignore_eos': True})
        bodies.append({'prompt': ids, 'max_tokens': args.generate, 'ignore_eos': True, 'stream': True})
        for t, seed in SAMPLED:
            bodies.append({'prompt': ids, 'max_tokens': args.generate, 'ignore_eos': True, 'temperature': t, 'seed': seed})
    results, same = {'py': [], 'vx': []}, 0
    for body in bodies:
        a, b = post(args.py, body), post(args.vx, body)
        results['py'].append(a)
        results['vx'].append(b)
        label = f"{len(body['prompt'])} tokens, T={body.get('temperature', 0)}, seed={body.get('seed', 0)}" \
                f"{', stream' if body.get('stream') else ''}"
        ok = a[0] == b[0] == 200 and a[1]['token_ids'] == b[1]['token_ids'] and a[1].get('text') == b[1].get('text')
        same += ok
        print(f"{'same' if ok else 'DIFFERENT'}: {label}: {len(a[1].get('token_ids', []))} tokens"
              + ('' if ok else f'\n  py {a}\n  vx {b}'), flush=True)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        for k, v in results.items():
            Path(args.out, f'replies-{k}.json').write_text(json.dumps(v, indent=1))
    print(f'{same} of {len(bodies)} requests the same')
    return 0 if same == len(bodies) else 1


if __name__ == '__main__':
    sys.exit(main())
