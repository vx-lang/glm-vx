"""Compare two reply files from host/serve/compare_serve.py --out (each a list of [status, choice], one per request):
the Python engine's against glm-vx-serve's, request by request: the same status, token ids and text. Exit status 0
when every request is the same.

    cmp_offline.py replies-py.json replies-vx.json
"""
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
same = 0
for i, (x, y) in enumerate(zip(a, b)):
    ok = x[0] == y[0] == 200 and x[1].get('token_ids') == y[1].get('token_ids') and x[1].get('text') == y[1].get('text')
    same += ok
    if not ok:
        xa, ya = x[1].get('token_ids') or [], y[1].get('token_ids') or []
        k = next((j for j, (p, q) in enumerate(zip(xa, ya)) if p != q), min(len(xa), len(ya)))
        print(f'request {i}: DIFFERENT from token {k} of {len(xa)}/{len(ya)}: py {xa[k:k + 6]} vx {ya[k:k + 6]}, '
              f'status {x[0]} {y[0]}')
print(f'{same} of {len(a)} requests the same as the Python engine ({len(b)} from glm-vx-serve)')
sys.exit(0 if same == len(a) == len(b) else 1)
