"""Send the same completions to two glm_vx.server --front instances and compare what comes back.

usage: detok_compare.py PORT_A PORT_B OUT_DIR     # send every case to both servers, save and compare
       detok_compare.py --saved OUT_DIR             # compare the saved bodies again
A is the engine that detokenizes in Python (main), B the front end that decodes the ids in Vx (front-detok).
Each case is sent to A, then B; the bodies are compared after dropping the fields that differ per request
(id, created and the `timings` block). Greedy cases must give the same token ids; a seeded case samples.

The run of 2026-11-29 used a filter that dropped keys containing 'time', which `timings` does not, so it
reported every case as different; README.md has the re-check with this filter."""
import json
import sys
import urllib.request
from pathlib import Path



def post(port, path, body):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=900) as r:
        raw = r.read().decode('utf-8')
    if not body.get('stream'):
        return json.loads(raw)
    return [line[6:] if line[6:] == '[DONE]' else json.loads(line[6:]) for line in raw.split('\n') if line.startswith('data: ')]


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in ('id', 'created', 'timings')}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def models(port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=60) as r:
        return json.loads(r.read())['data'][0]['id']


if sys.argv[1] == '--saved':
    files = sorted(Path(sys.argv[2]).glob('*.json'))
    same = 0
    for f in files:
        d = json.loads(f.read_text())
        if clean(d['python']) == clean(d['vx']):
            same += 1
        else:
            print('DIFFERS', f.stem)
    print(f'{len(files)} saved cases: {same} the same, {len(files) - same} differ')
    sys.exit(0)

A, B, OUT = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
model = models(A)
assert model == models(B), 'the two servers name different models'
prompts = ['Hello, world', '用中文介绍一下你自己', '🙂 emoji é ü ß', 'def fib(n):\n    ', 'The quick brown fox',
           '日本語のテキスト、カタカナ', '  leading spaces\n\nnewlines\t tab', 'Ω≈ç√∫ ∑∏ — “quotes”']
cases = []
for i, p in enumerate(prompts):
    base = {'prompt': p, 'max_tokens': 48, 'ignore_eos': True}
    cases += [(f'{i}-plain', base), (f'{i}-stream', {**base, 'stream': True}),
              (f'{i}-openai-stream', {**base, 'model': model, 'stream': True}),
              (f'{i}-openai', {**base, 'model': model})]
ids = [[(7919 * k + 13 * j) % 150000 + 1 for j in range(5)] for k in range(6)]
for k, prompt in enumerate(ids):
    cases += [(f'ids{k}-seeded-stream', {'prompt': prompt, 'max_tokens': 64, 'ignore_eos': True, 'temperature': 1.0,
                                          'seed': 7 + k, 'stream': True}),
              (f'ids{k}-greedy', {'prompt': prompt, 'max_tokens': 64, 'ignore_eos': True})]
same = differ = 0
for name, body in cases:
    a, b = clean(post(A, '/v1/completions', body)), clean(post(B, '/v1/completions', body))
    (OUT / f'{name}.json').write_text(json.dumps({'request': body, 'python': a, 'vx': b}, ensure_ascii=False, indent=1))
    if a == b:
        same += 1
    else:
        differ += 1
        print('DIFFERS', name)
print(f'{len(cases)} cases: {same} the same, {differ} differ')
