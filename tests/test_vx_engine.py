"""host/build/glm-vx-serve, the engine with no Python (#71, steps 5 and 6), against the Python engine.

CPU only: both engines serve the same CPU test model (glm-vx-serve --test-model; tests/vx_engine.py's
HashResident), so these tests check what replaced Python, not device arithmetic: the link's frames,
the scheduler's admissions and refusals, seeded sampling, the followers' commands, the front end's
restarts. glm_decode's steps were checked against ResidentGLM on GPUs (host/decode/README.md).
Build with host/serve/build.sh.
"""
import http.client
import json
import math
import os
import re
import signal
import socket
import struct
import subprocess
import time
import types
from pathlib import Path

import numpy as np
import pytest

from glm_vx import link as L
from tests.front_server import FRONT, free_port, listening
from tests.vx_engine import (ROOT, SAMPLE_CHECK, SERVE, HashResident, PyLink, VxLink, python_engine, serve_args)

pytestmark = pytest.mark.skipif(not SERVE.exists(), reason='needs host/serve/build.sh')

TOKENIZER = os.environ.get('GLM_TOKENIZER_JSON')


def per_request(replies):
    """The replies of each request id in order, without the fields that differ by run (timings, created,
    the request's name), and whether the link ended."""
    out, ended = {}, False
    for r in replies:
        if r is None:
            ended = True
            continue
        r = dict(r)
        for key in ('timings', 'created', 'name'):
            r.pop(key, None)
        if r['kind'] == 'done' and r['reason'] == 'cancelled':
            r.pop('completion_tokens')  # how far a cancelled request got depends on timing
        out.setdefault(r['id'], []).append(r)
    for rid, rs in out.items():  # how many tokens a cancelled request got depends on timing
        if rs[-1]['kind'] == 'done' and rs[-1]['reason'] == 'cancelled':
            out[rid] = [r for r in rs if r['kind'] != 'token']
    return out, ended


def finished(n):
    return lambda replies: sum(1 for r in replies if r and r['kind'] in ('done', 'error')) >= n


def both(frames, n_final, **engine):
    """Send `frames` to both engines; their replies per request once `n_final` requests have ended."""
    vx = VxLink(serve_args(**engine))
    scheduler, _resident, _ = python_engine(**engine)
    py = PyLink(scheduler)
    try:
        for f in frames:
            vx.send(f)
            py.send(f)
        a = vx.wait_for(finished(n_final))
        b = py.wait_for(finished(n_final))
    finally:
        rc = vx.close()
        py.close()
    assert rc == 0, vx.stderr.decode()
    return per_request(a)[0], per_request(b)[0]


# --------------------------------------------------------------- sampling
def test_sampling_draws_numpys_tokens(tmp_path):
    """glm_serve::sample is Scheduler._sample: numpy's PCG64 seeded through SeedSequence, its pairwise
    sum and choice. Its exp is correctly rounded where numpy's (AVX-512) is not always, so a token could
    differ only when a draw falls within ~1e-16 of a cumulative boundary: none here."""
    if not SAMPLE_CHECK.exists():
        pytest.skip('needs host/serve/build.sh')
    from glm_vx.scheduler import Request, Scheduler
    rs = np.random.default_rng(11)
    cases = []
    for n in [1, 2, 7, 129, 1000, 154880]:
        for temperature in [0.05, 0.7, 1.0, 1.3, 3.0]:
            for seed in [0, 1, 99, 2**32 - 1, 2**32 + 7, 2**64 - 1, int(rs.integers(0, 2**63))]:
                logits = (rs.standard_normal(n) * float(rs.choice([0.5, 4.0, 30.0]))).astype(np.float32)
                cases.append((seed, temperature, logits, 3 if n > 1000 else 6))
    data = [struct.pack('<I', len(cases))]
    for seed, t, logits, draws in cases:
        data.append(struct.pack('<QdI', seed, t, len(logits)) + logits.tobytes() + struct.pack('<I', draws))
    (tmp_path / 'cases.bin').write_bytes(b''.join(data))
    subprocess.run([str(SAMPLE_CHECK), str(tmp_path / 'cases.bin'), str(tmp_path / 'out.txt')], check=True)
    got = [list(map(int, line.split())) for line in (tmp_path / 'out.txt').read_text().splitlines()]
    assert len(got) == len(cases)
    for (seed, t, logits, draws), vx in zip(cases, got):
        stub = types.SimpleNamespace(model=types.SimpleNamespace(config={'vocab_size': len(logits)}))
        req = Request(tokens=(1,), max_tokens=1, temperature=t, seed=seed)
        req.rng = np.random.default_rng(seed)
        assert [Scheduler._sample(stub, logits, req) for _ in range(draws)] == vx, (seed, t, len(logits))


# --------------------------------------------------------------- the link
GREEDY = [([3, 17, 5, 5, 9, 200, 1], 8), ([44], 1), ([44], 2), (list(range(8)), 5), (list(range(9)), 3),
          (list(range(16)), 4), (list(range(17)), 4), (list(range(40)), 6), (list(range(100, 141)), 12)]


@pytest.mark.parametrize('prefill_chunk,prefill_rows', [(16, 8), (16, 16), (5, 3), (1, 1), (64, 2048)])
def test_greedy_requests_give_pythons_frames(prefill_chunk, prefill_rows):
    frames = [L.submit_frame(i + 1, prompt, n) for i, (prompt, n) in enumerate(GREEDY)]
    vx, py = both(frames, len(GREEDY), vocab=1000, prefill_chunk=prefill_chunk, prefill_rows=prefill_rows)
    assert vx == py
    assert all(r[-1]['reason'] == 'length' for r in vx.values())


def test_sampled_requests_give_pythons_tokens():
    reqs = []
    for t in (0.5, 1.0, 1.7):
        for seed in (0, 5, 2**40, 2**64 - 1):
            reqs.append(([7, 7, 3, 900, 12], 9, t, seed))
    reqs.append((list(range(30)), 5, 0.9, 77))  # its last prompt token's logits after a prefill
    frames = [L.submit_frame(i + 1, p, n, temperature=t, seed=s) for i, (p, n, t, s) in enumerate(reqs)]
    vx, py = both(frames, len(reqs), vocab=154880)
    assert vx == py


def test_mixed_greedy_and_sampled_requests_rewind_alike():
    """A sampled request after a greedy one starts after a step launched ahead was dropped, and the
    other way round."""
    reqs = [([1, 2, 3], 6, 0.0, 0), ([1, 2, 3], 6, 1.0, 4), ([9], 3, 0.0, 0), ([9, 9], 4, 0.3, 1), ([5] * 20, 3, 0.0, 0)]
    frames = [L.submit_frame(i + 1, p, n, temperature=t, seed=s) for i, (p, n, t, s) in enumerate(reqs)]
    vx, py = both(frames, len(reqs), vocab=1000, prefill_chunk=4, prefill_rows=3)
    assert vx == py


def test_eos_stops_a_request_unless_ignore_eos():
    scheduler, _r, _ = python_engine(vocab=1000)
    req = scheduler.submit([3, 17, 5], 6)
    tokens = []
    while (e := req.events.get(timeout=10))['type'] == 'token':
        tokens.append(e['token_id'])
    scheduler.close()
    eos = tokens[2]
    frames = [L.submit_frame(1, [3, 17, 5], 6), L.submit_frame(2, [3, 17, 5], 6, ignore_eos=True)]
    vx, py = both(frames, 2, vocab=1000, eos=(eos, 999))
    assert vx == py
    assert vx[1][-1]['reason'] == 'stop' and vx[1][-1]['completion_tokens'] == 3
    assert vx[2][-1]['reason'] == 'length'


# --------------------------------------------------------------- MTP (--mtp K)
def _greedy_tokens(prompts, **engine):
    """Each prompt's greedy tokens from the Python engine, one request at a time."""
    scheduler, _r, _ = python_engine(**engine)
    out = []
    for prompt, n in prompts:
        req = scheduler.submit(prompt, n)
        tokens = []
        while (e := req.events.get(timeout=10))['type'] == 'token':
            tokens.append(e['token_id'])
        out.append(tokens)
    scheduler.close()
    return out


@pytest.mark.parametrize('mtp,prefill_chunk,prefill_rows', [(3, 16, 8), (1, 16, 16), (7, 5, 3), (3, 1, 1), (5, 64, 2048)])
def test_mtp_greedy_requests_give_pythons_frames(mtp, prefill_chunk, prefill_rows):
    """--mtp K: the greedy tokens of each request are plain greedy decoding's, several a speculative step, with the
    same frames as the Python engine's (one-token prompts and requests of one or two tokens among them)."""
    frames = [L.submit_frame(i + 1, prompt, n) for i, (prompt, n) in enumerate(GREEDY)]
    vx, py = both(frames, len(GREEDY), vocab=1000, prefill_chunk=prefill_chunk, prefill_rows=prefill_rows, mtp=mtp)
    assert vx == py
    plain = _greedy_tokens(GREEDY, vocab=1000, prefill_chunk=prefill_chunk, prefill_rows=prefill_rows)
    for i, tokens in enumerate(plain):
        assert [r['token_id'] for r in vx[i + 1] if r['kind'] == 'token'] == tokens
        assert vx[i + 1][-1]['reason'] == 'length'


def test_mtp_steps_accept_some_drafts():
    """The test model's drafts disagree with the model now and then: steps accept all, some or none of theirs."""
    r = HashResident(1000, 256, 8, mtp_drafts=3)
    for t in range(10):
        r._feed(t)
    lengths, token = [], 7
    for _ in range(40):
        got = r.speculate(token, 4)
        lengths.append(len(got))
        token = got[-1]
    assert {1, 2, 3, 4} <= set(lengths), lengths


def test_mtp_eos_inside_a_step_stops_the_request():
    """A stop token among a step's accepted drafts ends the request there, as Scheduler._emit does."""
    prompt = [3, 17, 5]
    tokens = _greedy_tokens([(prompt, 12)], vocab=1000)[0]
    eos = tokens[4]
    frames = [L.submit_frame(1, prompt, 12), L.submit_frame(2, prompt, 12, ignore_eos=True)]
    vx, py = both(frames, 2, vocab=1000, eos=(eos,), mtp=4)
    assert vx == py
    assert vx[1][-1]['reason'] == 'stop' and vx[1][-1]['completion_tokens'] == tokens.index(eos) + 1
    assert vx[2][-1]['reason'] == 'length' and vx[2][-1]['completion_tokens'] == 12


def test_mtp_mixed_greedy_and_sampled_requests():
    """With --mtp, a sampled request still takes a token a step from its logits (F token 1)."""
    reqs = [([1, 2, 3], 9, 0.0, 0), ([1, 2, 3], 6, 1.0, 4), ([9], 5, 0.0, 0), ([9, 9], 4, 0.3, 1), ([5] * 20, 8, 0.0, 0)]
    frames = [L.submit_frame(i + 1, p, n, temperature=t, seed=s) for i, (p, n, t, s) in enumerate(reqs)]
    vx, py = both(frames, len(reqs), vocab=1000, prefill_chunk=4, prefill_rows=3, mtp=3)
    assert vx == py


def test_bad_values_are_the_requests_error():
    bad = [L.submit_frame(1, [1000], 3), L.submit_frame(2, [], 3), L.submit_frame(3, [1], 0),
           L.submit_frame(4, [1], 3, temperature=-1.0), L.submit_frame(5, [1], 3, temperature=math.nan),
           L.submit_frame(6, [1], 3, temperature=math.inf), L.submit_frame(7, list(range(60)), 200),
           L.submit_frame(8, 'some text', 3), L.submit_frame(9, [5, 6], 3)]
    vx, py = both(bad, 9, vocab=1000, max_context=256)
    assert vx == py
    assert [vx[i][0]['kind'] for i in range(1, 9)] == ['error'] * 8 and vx[9][-1]['kind'] == 'done'


def test_admission_waiting_and_busy():
    """max_waiting 2 and a token budget under the context: a request past the budget is busy at once;
    the third waiting one is busy; the waiting ones run in order."""
    frames = [L.submit_frame(1, [1, 2], 300), L.submit_frame(2, [3], 5), L.submit_frame(3, [4], 5),
              L.submit_frame(4, [5], 5), L.submit_frame(5, list(range(10)), 395)]
    vx, py = both(frames, 5, vocab=154880, max_context=512, token_budget=400, max_waiting=2)
    assert vx == py
    assert vx[4] == [{'kind': 'error', 'id': 4, 'code': 1, 'message': 'admission capacity exhausted'}]
    assert vx[5][0]['code'] == 1


def test_cancel_a_waiting_and_the_active_request():
    frames = [L.submit_frame(1, [1, 2], 3000), L.submit_frame(2, [3], 5), L.cancel_frame(2), L.cancel_frame(77),
              L.cancel_frame(1), L.submit_frame(3, [8, 8], 4)]
    vx, py = both(frames, 3, vocab=154880, max_context=4096)
    assert vx == py
    assert vx[1][-1]['reason'] == 'cancelled' and vx[2][-1]['reason'] == 'cancelled'
    assert vx[2][-1]['prompt_tokens'] == 1


def test_status_is_pythons_health():
    frames = [L.submit_frame(1, [1], 2), L.status_request_frame(5)]
    vx = VxLink(serve_args(vocab=1000, token_budget=300, max_waiting=3, max_pending_events=16))
    scheduler, _r, _ = python_engine(vocab=1000, token_budget=300, max_waiting=3, max_pending_events=16)
    py = PyLink(scheduler)
    try:
        for link in (vx, py):
            for f in frames:
                link.send(f)
        has = lambda rs: any(r and r['kind'] == 'status' for r in rs)
        a = [r for r in vx.wait_for(has) if r and r['kind'] == 'status'][0]
        b = [r for r in py.wait_for(has) if r and r['kind'] == 'status'][0]
    finally:
        vx.close()
        py.close()
    a, b = json.loads(a['json']), json.loads(b['json'])
    for d in (a, b):  # whether request 1 still runs when the status is read depends on timing
        d.pop('active_requests'), d.pop('reserved_tokens')
    assert a == b


@pytest.mark.parametrize('data', [b'\0\0\0\0', struct.pack('<I', (1 << 22) + 1), L.frame(b'\x09'),
                                  L.frame(b'\x01' + b'\0' * 10), L.frame(struct.pack('<BQ', 3, 1) + b'x'),
                                  L.frame(struct.pack('<BQIdQBI', 1, 1, 3, 0.0, 0, 2, 0)),
                                  L.submit_frame(1, [1, 2], 2)[:-3]])
def test_malformed_frames_end_the_link(data):
    vx = VxLink(serve_args(vocab=1000))
    vx.send(L.submit_frame(1, [5], 1))
    vx.wait_for(finished(1))
    vx.send(data)
    vx.process.stdin.close()
    assert vx.wait(30) == 1
    assert b'the link ended' in vx.stderr, vx.stderr


def test_an_id_in_use_ends_the_link():
    vx = VxLink(serve_args(vocab=154880, max_context=4096))
    vx.send(L.submit_frame(1, [5], 3000))
    vx.send(L.submit_frame(1, [6], 3))
    assert vx.wait(30) == 1
    assert b'request id 1 is in use' in vx.stderr


# --------------------------------------------------------------- followers
def test_followers_get_locksteps_commands(tmp_path):
    """--tp 3: each follower gets the lines gpu/tp_serve.py's Lockstep writes for the same requests."""
    reqs = [([1, 2, 3], 6, 0.0, 0), ([1, 2, 3], 6, 1.0, 4), (list(range(20)), 3, 0.0, 0), ([9, 9], 4, 0.3, 1),
            ([44], 1, 0.0, 0), ([5] * 11, 5, 0.0, 0)]
    engine = dict(vocab=1000, prefill_chunk=8, prefill_rows=3)
    vx = VxLink(serve_args(**engine, ranks=3, command_log=tmp_path / 'commands'))
    _s, _r, recorders = python_engine(**engine, followers=2)
    py = PyLink(_s)
    try:
        for i, (p, n, t, s) in enumerate(reqs):  # one at a time, as a client that waits for each
            f = L.submit_frame(i + 1, p, n, temperature=t, seed=s)
            vx.send(f)
            py.send(f)
            vx.wait_for(finished(i + 1))
            py.wait_for(finished(i + 1))
    finally:
        rc = vx.close()
        py.close()
    assert rc == 0, vx.stderr.decode()
    python_lines = recorders[0].stdin.lines
    assert recorders[1].stdin.lines == python_lines
    for r in (1, 2):
        lines = (tmp_path / f'commands.{r}').read_text().splitlines()
        assert lines == python_lines + ['Q'], r
    assert any(line.startswith('S') for line in python_lines) and any(line.startswith('C 0') for line in python_lines)


def test_followers_get_locksteps_commands_with_mtp(tmp_path):
    """--tp 3 --mtp 3: the followers get Lockstep's lines, with the prompt's last token as F token 2 and the
    speculative steps as V token budget."""
    reqs = [([1, 2, 3], 9, 0.0, 0), ([1, 2, 3], 6, 1.0, 4), (list(range(20)), 7, 0.0, 0), ([44], 5, 0.0, 0),
            ([44], 1, 0.0, 0), ([5] * 11, 2, 0.0, 0)]
    engine = dict(vocab=1000, prefill_chunk=8, prefill_rows=3, mtp=3)
    vx = VxLink(serve_args(**engine, ranks=3, command_log=tmp_path / 'commands'))
    _s, _r, recorders = python_engine(**engine, followers=2)
    py = PyLink(_s)
    try:
        for i, (p, n, t, s) in enumerate(reqs):
            f = L.submit_frame(i + 1, p, n, temperature=t, seed=s)
            vx.send(f)
            py.send(f)
            vx.wait_for(finished(i + 1))
            py.wait_for(finished(i + 1))
    finally:
        rc = vx.close()
        py.close()
    assert rc == 0, vx.stderr.decode()
    python_lines = recorders[0].stdin.lines
    for r in (1, 2):
        lines = (tmp_path / f'commands.{r}').read_text().splitlines()
        assert lines == python_lines + ['Q'], r
    assert any(re.fullmatch(r'F \d+ 2', line) for line in python_lines)
    assert any(line.startswith('V ') for line in python_lines) and any(line.startswith('F ') and line.endswith(' 1')
                                                                       for line in python_lines)
    assert not any(line[0] in 'DSW' for line in python_lines)


def test_a_follower_that_exits_stops_the_server(tmp_path):
    vx = VxLink(serve_args(vocab=1000, ranks=2))
    vx.send(L.submit_frame(1, [5], 2))
    vx.wait_for(finished(1))
    out = subprocess.run(['pgrep', '-f', '-P', str(vx.process.pid), 'glm-vx-serve'], capture_output=True, text=True)
    followers = [int(p) for p in out.stdout.split()]
    assert len(followers) == 1
    os.kill(followers[0], signal.SIGKILL)
    assert vx.wait(30) == 1
    assert b'tensor-parallel rank 1 exited' in vx.stderr


# --------------------------------------------------------------- HTTP through the front end
def _request(port, method, path, body=None):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
    c.request(method, path, body=None if body is None else json.dumps(body),
              headers={'Content-Type': 'application/json'})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def _strip(value):
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k not in ('id', 'created', 'timings')}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def _sse(data):
    return [json.loads(line[6:]) for line in data.decode().split('\n') if line.startswith('data: {')]


def _wait_listening(port, process, seconds=60):
    deadline = time.monotonic() + seconds
    while not listening(port):
        assert process.poll() is None, process.stderr.read().decode()
        assert time.monotonic() < deadline
        time.sleep(0.05)


@pytest.fixture
def engines():
    """glm-vx-serve with the front end, and the Python engine with the same front end (FrontEnd)."""
    if not FRONT.exists():
        pytest.skip('needs front/build.sh')
    from glm_vx.link import FrontEnd
    vocab = 154880 if TOKENIZER else 1000
    engine = dict(vocab=vocab, max_context=512, max_waiting=4, eos=(7,))
    port_vx, port_py = free_port('127.0.0.1'), free_port('127.0.0.1')
    args = serve_args(**engine, front=FRONT, port=port_vx, heartbeat_ms=10000)
    if TOKENIZER:
        args += ['--tokenizer', TOKENIZER]
    vx = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    scheduler, _r, _ = python_engine(**engine)
    py = FrontEnd(FRONT, '127.0.0.1', port_py, scheduler, None, 'glm-vx-test-hash', heartbeat_seconds=10,
                  tokenizer_path=TOKENIZER)
    try:
        _wait_listening(port_vx, vx)
        _wait_listening(port_py, py.process)
        yield vx, port_vx, port_py
    finally:
        vx.send_signal(signal.SIGTERM)
        vx.wait(30)
        py.close()
        scheduler.close()


BODIES = [{'prompt': [3, 17, 5], 'max_tokens': 6}, {'prompt': [3, 17, 5], 'max_tokens': 6, 'stream': True},
          {'prompt': [44, 8], 'max_tokens': 5, 'temperature': 0.8, 'seed': 9},
          {'model': 'glm-vx-test-hash', 'prompt': [1, 2, 3, 4], 'max_tokens': 4, 'stream': True,
           'stream_options': {'include_usage': True}},
          {'prompt': [3, 17, 5], 'max_tokens': 6, 'ignore_eos': True}, {'prompt': [99999999], 'max_tokens': 2},
          {'prompt': [1], 'max_tokens': 2, 'n': 2}, {'prompt': list(range(300)), 'max_tokens': 300}]


def test_http_replies_are_the_python_engines(engines):
    vx, port_vx, port_py = engines
    bodies = list(BODIES)
    if TOKENIZER:
        bodies += [{'prompt': 'The capital of France is', 'max_tokens': 8},
                   {'model': 'glm-vx-test-hash', 'prompt': 'Hello', 'max_tokens': 5, 'stream': True}]
    for body in bodies:
        a, b = _request(port_vx, 'POST', '/v1/completions', body), _request(port_py, 'POST', '/v1/completions', body)
        assert a[0] == b[0], body
        if body.get('stream'):
            assert _strip(_sse(a[1])) == _strip(_sse(b[1])), body
        else:
            assert _strip(json.loads(a[1])) == _strip(json.loads(b[1])), body
    a, b = _request(port_vx, 'GET', '/health'), _request(port_py, 'GET', '/health')
    assert json.loads(a[1]) == json.loads(b[1])
    assert _request(port_vx, 'GET', '/v1/models') == _request(port_py, 'GET', '/v1/models')


def test_a_front_end_that_stops_is_restarted(engines):
    vx, port_vx, _ = engines
    out = subprocess.run(['pgrep', '-P', str(vx.pid), '-f', 'glm-vx-front'], capture_output=True, text=True)
    (front,) = [int(p) for p in out.stdout.split()]
    os.kill(front, signal.SIGKILL)
    deadline = time.monotonic() + 30
    while True:
        out = subprocess.run(['pgrep', '-P', str(vx.pid), '-f', 'glm-vx-front'], capture_output=True, text=True)
        pids = [int(p) for p in out.stdout.split()]
        if pids and pids != [front] and listening(port_vx):
            break
        assert time.monotonic() < deadline and vx.poll() is None
        time.sleep(0.05)
    status, data = _request(port_vx, 'GET', '/health')
    assert status == 200 and json.loads(data)['front_end_restarts'] == 1
    status, data = _request(port_vx, 'POST', '/v1/completions', {'prompt': [1, 2], 'max_tokens': 3})
    assert status == 200 and json.loads(data)['usage']['completion_tokens'] == 3


def _package_of(path):
    """The package an audit line's file is in: host/gpu_sys, host/build/decode_kernels, ..., or `Vx stdlib`."""
    p = Path(path)
    try:
        parts = p.resolve().relative_to(ROOT).parts
    except ValueError:
        return 'Vx stdlib' if 'stdlib' in p.parts else str(p)
    return '/'.join(parts[:3] if parts[:2] == ('host', 'build') else parts[:2])


def test_trusted_code_is_only_in_gpu_sys_proc_sys_and_the_kernels_helpers():
    """host/serve/build.sh's `vxc --audit`: glm_serve, glm_decode, reader and front build with --no-trusted-code, so
    the trusted code is gpu_sys (CUDA), proc_sys (pipes and processes), the device helpers that glm_kernels pastes in
    (host/build/decode_kernels, as glm_decode's audit) and Vx's own std."""
    audit = SERVE.parent / 'glm-vx-serve-audit.txt'
    if not audit.exists():
        pytest.skip('no host/build/glm-vx-serve-audit.txt')
    places = {}
    for line in audit.read_text().splitlines():
        m = re.match(r'(/[^:]+):\d+:\d+: (trusted code|an `assume` trusts)', line)
        if m:
            package = _package_of(m.group(1))
            places[package] = places.get(package, 0) + 1
    assert {'host/gpu_sys', 'host/proc_sys'} <= set(places), places
    assert set(places) <= {'host/gpu_sys', 'host/proc_sys', 'host/build/decode_kernels', 'Vx stdlib'}, places
