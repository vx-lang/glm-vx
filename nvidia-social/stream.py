#!/usr/bin/env python3
"""Live demo client: stream one completion from glm-vx-serve and print its speed.

Prints the text as it arrives, then the time to first token and the decode speed (ms per token after the first, as
InferenceX computes TPOT). Standard library only, so it runs on any box with Python 3.

    python3 nvidia-social/stream.py --url http://127.0.0.1:8104 --max-tokens 1500 "Explain ..."
"""
import argparse
import json
import sys
import time
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('prompt', nargs='?', default='Explain why register spills hurt tensor-core kernels on Hopper.')
    p.add_argument('--url', default='http://127.0.0.1:8104')
    p.add_argument('--max-tokens', type=int, default=1500)
    p.add_argument('--model', help="default: the server's first model from /v1/models")
    a = p.parse_args()
    url = a.url.rstrip('/')
    model = a.model or json.load(urllib.request.urlopen(url + '/v1/models', timeout=10))['data'][0]['id']
    body = dict(model=model, prompt=a.prompt, max_tokens=a.max_tokens, temperature=0, stream=True,
                ignore_eos=True, stream_options=dict(include_usage=True))
    req = urllib.request.Request(url + '/v1/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    start = time.perf_counter()
    first = last = None
    events = 0
    usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b'data: '):
                continue
            data = line[6:]
            if data == b'[DONE]':
                break
            event = json.loads(data)
            usage = event.get('usage') or usage
            for choice in event.get('choices', []):
                text = choice.get('text') or ''
                # A token's event: text, or token ids, or (a partial UTF-8 character) neither but not yet finished.
                if text or choice.get('token_ids') or choice.get('finish_reason') is None:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    events += 1
                    sys.stdout.write(text)
                    sys.stdout.flush()
    tokens = (usage or {}).get('completion_tokens') or events
    print('\n')
    if first is None:
        sys.exit('no tokens arrived')
    ttft = first - start
    if tokens > 1 and last > first:
        tpot = (last - first) / (tokens - 1)
        print(f'{tokens} tokens   time to first token {ttft:.3f} s   '
              f'decode {tpot * 1000:.2f} ms/token = {1 / tpot:.1f} tokens/s')
    else:
        print(f'{tokens} tokens   time to first token {ttft:.3f} s')


if __name__ == '__main__':
    main()
