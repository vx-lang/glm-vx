"""glm-vx-serve --batch N (#82) on the CPU test model: requests decoded together each get what they get alone.

Batched serving is Vx only (the maintainer, 2026-12-06), so the reference is the same server one request at a time
(no --batch), whose frames tests/test_vx_engine.py checks against the Python engine. The test model's tokens depend
only on a sequence's own tokens, so a request's frames must not change with what it is batched with; on the GPUs
they may (SGLang's numerics), and that is checked there. CPU only. Build with host/serve/build.sh.
"""
import json

import pytest

from glm_vx import link as L
from tests.test_vx_engine import GREEDY, finished, per_request
from tests.vx_engine import SERVE, VxLink, serve_args

pytestmark = pytest.mark.skipif(not SERVE.exists(), reason='needs host/serve/build.sh')


def served(args, frames, n_final):
    """Each request's frames from glm-vx-serve `args` once `n_final` requests have ended."""
    vx = VxLink(args)
    try:
        for f in frames:
            vx.send(f)
        replies = vx.wait_for(finished(n_final))
    finally:
        rc = vx.close()
    assert rc == 0, vx.stderr.decode()
    return per_request(replies)[0]


def alone_and_batched(frames, n_final, batch, **engine):
    alone = served(serve_args(**engine), frames, n_final)
    together = served(serve_args(**engine) + ['--batch', str(batch)], frames, n_final)
    return alone, together


@pytest.mark.parametrize('batch,prefill_chunk,prefill_rows', [(1, 16, 8), (3, 16, 8), (4, 5, 3), (9, 64, 2048),
                                                               (16, 1, 1)])
def test_batched_requests_get_their_frames_alone(batch, prefill_chunk, prefill_rows):
    frames = [L.submit_frame(i + 1, prompt, n) for i, (prompt, n) in enumerate(GREEDY)]
    alone, together = alone_and_batched(frames, len(GREEDY), batch, vocab=1000, token_budget=4096,
                                        prefill_chunk=prefill_chunk, prefill_rows=prefill_rows)
    assert together == alone
    assert all(r[-1]['reason'] == 'length' for r in together.values())


def test_eos_ends_one_request_of_a_batch():
    # Token 0 is an eos: requests that choose it stop there; the others go on, as alone.
    reqs = [(list(range(k, k + 7)), 40) for k in range(12)]
    frames = [L.submit_frame(i + 1, p, n) for i, (p, n) in enumerate(reqs)]
    alone, together = alone_and_batched(frames, len(reqs), 5, vocab=50, token_budget=4096, eos=(0,))
    assert together == alone
    reasons = {r[-1]['reason'] for r in together.values()}
    assert reasons == {'stop', 'length'}, reasons


def test_more_requests_than_slots_wait_and_take_freed_slots():
    # 2 slots, 7 requests: the waiting ones take a slot as one ends, and start their sequence afresh there.
    reqs = [([3 * k + 1, 2, 9][:1 + k % 3], 3 + k) for k in range(7)]
    frames = [L.submit_frame(i + 1, p, n) for i, (p, n) in enumerate(reqs)]
    alone, together = alone_and_batched(frames, len(reqs), 2, vocab=1000, token_budget=4096)
    assert together == alone


def test_a_cancelled_request_frees_its_slot():
    frames = [L.submit_frame(1, [1, 2], 200), L.submit_frame(2, [3, 4, 5], 6), L.cancel_frame(1),
              L.submit_frame(3, [7], 5), L.submit_frame(4, [8, 8, 8], 4)]
    got = served(serve_args(vocab=154880, max_context=512, token_budget=4096) + ['--batch', '2'], frames, 4)
    alone = served(serve_args(vocab=154880, max_context=512, token_budget=4096),
                   [L.submit_frame(2, [3, 4, 5], 6), L.submit_frame(3, [7], 5), L.submit_frame(4, [8, 8, 8], 4)], 3)
    assert got[1][-1]['reason'] == 'cancelled'
    for rid in (2, 3, 4):
        assert got[rid] == alone[rid]


def test_sampled_requests_in_a_batch_draw_what_they_draw_alone():
    # Each sampled request draws from its own row's logits with its own generator, one draw a token, as one at a time;
    # greedy ones batched with them are unchanged.
    reqs = []
    for t in (0.5, 1.0, 1.7):
        for seed in (0, 5, 2**40):
            reqs.append(([7, 7, 3, 900, 12], 9, t, seed))
    reqs += [([1, 2, 3], 6, 0.0, 0), (list(range(30)), 5, 0.9, 77), ([9], 4, 0.0, 0)]
    frames = [L.submit_frame(i + 1, p, n, temperature=t, seed=s) for i, (p, n, t, s) in enumerate(reqs)]
    alone, together = alone_and_batched(frames, len(reqs), 4, vocab=154880, token_budget=8192, prefill_chunk=4,
                                        prefill_rows=3)
    assert together == alone
    assert all(r[-1]['reason'] == 'length' for r in together.values())


def test_status_has_the_batch_as_max_sequences():
    vx = VxLink(serve_args(vocab=1000) + ['--batch', '6'])
    try:
        vx.send(L.status_request_frame(5))
        status = [r for r in vx.wait_for(lambda rs: any(r and r['kind'] == 'status' for r in rs))
                  if r and r['kind'] == 'status'][0]
    finally:
        vx.close()
    assert json.loads(status['json'])['max_sequences'] == 6


def test_followers_take_the_batched_commands(tmp_path):
    # --tp 3: the followers obey K, C and B lines (each its own test model), and the frames are one rank's.
    reqs = [(list(range(k, k + 2 + k)), 4 + k) for k in range(5)]
    frames = [L.submit_frame(i + 1, p, n) for i, (p, n) in enumerate(reqs)]
    engine = dict(vocab=1000, token_budget=4096, prefill_chunk=4, prefill_rows=3)
    one = served(serve_args(**engine) + ['--batch', '3'], frames, len(reqs))
    three = served(serve_args(**engine, ranks=3, command_log=tmp_path / 'commands') + ['--batch', '3'], frames,
                   len(reqs))
    assert three == one
    for r in (1, 2):
        lines = (tmp_path / f'commands.{r}').read_text().splitlines()
        assert any(line.startswith('B ') for line in lines) and any(line.startswith('K ') for line in lines)
        assert all(len(line.split()) % 4 == 1 for line in lines if line.startswith('B '))
        assert any(line.startswith('C 0 ') for line in lines)
        assert len([line for line in lines if line.startswith('B ')]) >= max(n for _p, n in reqs)
