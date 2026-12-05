"""The Python engine that tests/test_vx_engine.py checks host/build/glm-vx-serve against (#71, step 5).

HashResident is glm-vx-serve's CPU test model (host/glm_serve/hash.vx) behind ResidentGLM's serving
surface: reset, rewind, forward, device_step / device_token (device_decode=True), prefill_chunk
(prefill_rows), preload and close; with mtp_drafts (--mtp K), its own drafts for the speculator
(HashPromptRows). Over it, the Python engine is the one server.py runs for --backend vx-gpu-resident:
Scheduler(ResidentSequenceModel(...)), with gpu/tp_serve.py's Lockstep when there are followers, and
glm_vx/link.py's EngineLink or FrontEnd. Its tokens mean nothing.
"""
import os
import subprocess
import threading
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SERVE = ROOT / 'host' / 'build' / 'glm-vx-serve'
SAMPLE_CHECK = ROOT / 'host' / 'build' / 'sample_check'

M64 = (1 << 64) - 1
K = 0x9E3779B97F4A7C15
D = 0x5BD1E995  # the draft rule's salt (hash.vx)


def mix64(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def _mix64_array(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _next_state(state, token, position):
    return mix64((state + (int(token) + 1) * K + (position + 1)) & M64)


class _Norm:
    """ResidentGLM.norm's download(), for ResidentSequenceModel's PromptRows.token (unused: HashPromptRows)."""

    def download(self):
        return b'\0\0\0\0'


class HashResident:
    """glm-vx-serve --test-model VOCAB [--mtp K], as a ResidentGLM (device_decode=True, prefill_rows=R,
    mtp_drafts=K)."""
    name = 'vx-gpu-resident'
    device_decode = True
    DEVICE_SLOTS = 4

    def __init__(self, vocab, max_tokens, prefill_rows, mtp_drafts=0):
        self.vocab, self.max_tokens, self.prefill_rows = vocab, max_tokens, prefill_rows
        self.mtp_drafts, self.norm = mtp_drafts, _Norm()
        self.h = [0] * (max_tokens + 1)
        self.position, self._device_position, self._chosen = 0, None, None
        self.tickets, self.slots = 0, [None] * self.DEVICE_SLOTS
        self.calls = []

    def _feed(self, token):
        p = self.position
        if p >= self.max_tokens:
            raise ValueError(f'sequence exceeds max_tokens={self.max_tokens}')
        if not 0 <= int(token) < self.vocab:
            raise ValueError('token_id must be an integer in the vocabulary')
        self.h[p + 1] = _next_state(self.h[p], token, p)
        self.position = p + 1

    def _logits_of(self, state):
        v = np.arange(self.vocab, dtype=np.uint64)
        with np.errstate(over='ignore'):
            bits = _mix64_array(np.uint64(state) ^ (v * np.uint64(K))) >> np.uint64(40)
        return bits.astype(np.float32) * np.float32(2.0 ** -21) - np.float32(4.0)

    def logits(self):
        return self._logits_of(self.h[self.position])

    def speculate(self, token, budget):
        """hash.vx's speculative step (gpu/speculative.Speculator.step's rule over this model's own drafts):
        its tokens, at most budget."""
        self.calls.append(f'V {token} {budget}')
        start = self.position
        k = min(self.mtp_drafts, budget - 1)
        if start == 1:  # a one-token prompt's first step drafts nothing
            k = 0
        if start + k + 1 > self.max_tokens:
            raise ValueError(f'sequence exceeds max_tokens={self.max_tokens}')
        drafts, state = [], _next_state(self.h[start], token, start)
        for j in range(k):
            best = int(np.argmax(self._logits_of(state)))
            draft = (best + 1) % self.vocab if mix64(state ^ D) % 4 == 0 else best
            drafts.append(draft)
            state = _next_state(state, draft, start + 1 + j)
        self._feed(token)
        verified = [int(np.argmax(self.logits()))]
        for d in drafts:
            self._feed(d)
            verified.append(int(np.argmax(self.logits())))
        accepted = 0
        while accepted < k and drafts[accepted] == verified[accepted]:
            accepted += 1
        self.position, self._device_position = start + accepted + 1, None
        return (drafts[:accepted] + [verified[accepted]])[:budget]

    def reset(self):
        self.calls.append('R')
        self.position, self._device_position = 0, None

    def rewind(self, position):
        self.calls.append(f'W {position}')
        if not 0 <= int(position) <= self.position:
            raise ValueError(f'cannot rewind to {position} from {self.position}')
        self.position, self._device_position = int(position), None

    def forward(self, token_id, *, logits=True):
        self.calls.append(f'F {token_id} {2 if logits == "greedy" else 1 if logits else 0}')
        self._device_position = None
        self._feed(token_id)
        out = self.logits()
        if logits == 'greedy':
            return int(np.argmax(out))
        return out if logits else None

    def device_step(self, token_id=None, *, readback=True):
        self.calls.append('S' if token_id is None else f'D {token_id}')
        if token_id is None:
            if self._device_position != self.position:
                raise RuntimeError('device_step without a token must follow a device_step')
            token_id = self._chosen
        position = self.position
        self._feed(token_id)
        self._chosen = int(np.argmax(self.logits()))
        self._device_position = self.position
        if not readback:
            return None
        number = self.tickets
        self.tickets += 1
        self.slots[number % self.DEVICE_SLOTS] = self._chosen
        return number, position

    def device_token(self, ticket):
        number, _position = ticket
        if not self.tickets - self.DEVICE_SLOTS <= number < self.tickets:
            raise RuntimeError(f'device_step ticket {number} is no longer held')
        return self.slots[number % self.DEVICE_SLOTS]

    def prefill_chunk(self, token_ids, *, logits=False):
        self.calls.append('C 0 ' + ' '.join(str(int(t)) for t in token_ids))
        if len(token_ids) > self.prefill_rows:
            raise ValueError('a chunk past prefill_rows')
        for t in token_ids:
            self._feed(t)
        self._device_position = None

    def preload(self):
        self.calls.append('P')
        return 0

    def close(self):
        pass


class HashPromptRows:
    """gpu/speculative.PromptRows over HashResident, which drafts on its own: its speculator's steps are
    HashResident.speculate."""

    def __init__(self, resident):
        self.resident = resident

    def chunk(self, token_ids):
        pass

    def token(self, token_id, hidden):
        pass

    def speculator(self, draft_tokens):
        return types.SimpleNamespace(step=self.resident.speculate)


def _hash_sequence_model():
    from gpu.resident import ResidentSequenceModel

    class HashSequenceModel(ResidentSequenceModel):
        """ResidentSequenceModel with HashPromptRows in place of gpu/speculative's."""

        def _spec_reset(self):
            self._spec = None
            if self.mtp_drafts:
                self._prompt = HashPromptRows(getattr(self.resident, 'resident', self.resident))
    return HashSequenceModel


class _Pipe:
    """A follower's stdin for Lockstep: the lines it was sent."""

    def __init__(self):
        self.lines = []

    def write(self, data):
        self.lines.extend(data.decode().splitlines())

    def flush(self):
        pass


class RecordingFollower:
    """What Lockstep needs of a follower process: stdin, poll() and wait()."""

    def __init__(self):
        self.stdin = _Pipe()

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def python_engine(vocab, *, max_context=256, token_budget=None, max_waiting=32, max_pending_events=64,
                  prefill_chunk=16, prefill_rows=8, eos=(), followers=0, mtp=0):
    """(scheduler, resident, followers): server.py's engine for --backend vx-gpu-resident over HashResident,
    with Lockstep and `followers` recording followers when there are any; mtp: ResidentGLM's mtp_drafts."""
    from glm_vx.scheduler import Scheduler
    ResidentSequenceModel = _hash_sequence_model()
    resident = HashResident(vocab, max_context, prefill_rows, mtp_drafts=mtp)
    config = {'vocab_size': vocab, 'max_position_embeddings': max_context, 'eos_token_id': list(eos)}
    model = types.SimpleNamespace(config=config)
    recorders = []
    wrapped = resident
    if followers:
        from gpu.tp_serve import Lockstep
        recorders = [RecordingFollower() for _ in range(followers)]
        tp = types.SimpleNamespace(collective=types.SimpleNamespace(finish=lambda: None))
        wrapped = Lockstep(resident, tp, recorders)
    wrapped.preload()  # server.py's preloaded(), as glm-vx-serve does at its start
    sequence = ResidentSequenceModel(model, wrapped)
    scheduler = Scheduler(sequence, max_sequences=1, token_budget=token_budget or max_context,
                          prefill_chunk=prefill_chunk, max_pending_events=max_pending_events, max_waiting=max_waiting)
    return scheduler, resident, recorders


def serve_args(vocab, *, max_context=256, token_budget=None, max_waiting=32, max_pending_events=64, prefill_chunk=16,
               prefill_rows=8, eos=(), ranks=1, front='-', port=None, command_log=None, heartbeat_ms=None, mtp=0):
    """glm-vx-serve's command line for the same engine as python_engine's."""
    args = [str(SERVE), '--test-model', str(vocab), '--max-context', str(max_context),
            '--token-budget', str(token_budget or max_context), '--max-waiting', str(max_waiting),
            '--max-pending-events', str(max_pending_events), '--prefill-chunk', str(prefill_chunk),
            '--prefill-rows', str(prefill_rows), '--tp', str(ranks), '--front', str(front)]
    if eos:
        args += ['--test-eos', ','.join(str(e) for e in eos)]
    if port is not None:
        args += ['--port', str(port)]
    if command_log is not None:
        args += ['--command-log', str(command_log)]
    if heartbeat_ms is not None:
        args += ['--heartbeat-ms', str(heartbeat_ms)]
    if mtp:
        args += ['--mtp', str(mtp)]
    return args


class VxLink:
    """glm-vx-serve --front -: its link on our pipes. send() frames, replies() parsed reply dicts."""

    def __init__(self, args, env=None):
        self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        env=env)
        self.replies, self.lock = [], threading.Condition()
        self.stderr = b''
        threading.Thread(target=self._read, daemon=True).start()
        self._err = threading.Thread(target=self._read_err, daemon=True)
        self._err.start()

    def _read(self):
        from glm_vx.link import parse_reply, read_frame
        while True:
            try:
                payload = read_frame(self.process.stdout)
            except Exception:
                payload = None
            with self.lock:
                if payload is None:
                    self.replies.append(None)
                    self.lock.notify_all()
                    return
                self.replies.append(parse_reply(payload))
                self.lock.notify_all()

    def _read_err(self):
        self.stderr = self.process.stderr.read()

    def send(self, data):
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def wait_for(self, predicate, timeout=30):
        with self.lock:
            if not self.lock.wait_for(lambda: predicate(self.replies), timeout):
                raise TimeoutError(f'replies so far: {self.replies}')
            return list(self.replies)

    def wait(self, timeout=30):
        """The exit code, once the program has ended and its standard error is read."""
        code = self.process.wait(timeout)
        self._err.join(10)
        return code

    def close(self):
        try:
            self.process.stdin.close()
        except OSError:
            pass
        return self.wait(30)


class PyLink:
    """The Python engine's EngineLink on a pair of pipes, with VxLink's interface."""

    def __init__(self, scheduler):
        from glm_vx.link import EngineLink
        self.scheduler = scheduler
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        self._to_engine = os.fdopen(w_in, 'wb')
        self._from_engine = os.fdopen(r_out, 'rb')
        self.link = EngineLink(scheduler, os.fdopen(r_in, 'rb'), os.fdopen(w_out, 'wb'),
                               status=lambda: {'status': 'ok', 'model': 'glm-vx-test-hash', 'backend': 'vx-gpu-resident',
                                               'front_end_restarts': 0, **scheduler.status()})
        self.error = None
        self.replies, self.lock = [], threading.Condition()
        threading.Thread(target=self._run, daemon=True).start()
        threading.Thread(target=self._read, daemon=True).start()

    def _run(self):
        try:
            self.link.run()
        except Exception as exc:  # a ProtocolError ends the link
            self.error = exc
        finally:
            self.link.writer.close()

    def _read(self):
        from glm_vx.link import parse_reply, read_frame
        while True:
            try:
                payload = read_frame(self._from_engine)
            except Exception:
                payload = None
            with self.lock:
                self.replies.append(None if payload is None else parse_reply(payload))
                self.lock.notify_all()
                if payload is None:
                    return

    def send(self, data):
        self._to_engine.write(data)
        self._to_engine.flush()

    def wait_for(self, predicate, timeout=30):
        with self.lock:
            if not self.lock.wait_for(lambda: predicate(self.replies), timeout):
                raise TimeoutError(f'replies so far: {self.replies}')
            return list(self.replies)

    def close(self):
        self._to_engine.close()
        self.scheduler.close()
