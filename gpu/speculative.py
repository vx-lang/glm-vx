"""MTP speculative decoding on the device (#16): glm_vx/speculative.py's generate() over a ResidentGLM.

The MTP layer drafts with ResidentGLM.mtp_step and the model verifies the next token and the drafts
as one forward_many step, so each weight is read once for all of them. The rule is the CPU one,
with its functions: greedy (the model's greedy tokens whatever the drafts) or speculative sampling
(the model's distribution). Rolling back is moving the positions back: a cache row past a
position is never read, and the next step at that position writes it again. So the drafts' rows
are simply overwritten, and the MTP layer runs again on the accepted positions with the model's own
hidden states, as on the CPU.

  resident = ResidentGLM(model, max_tokens=..., mtp=True, fp8_kernels='x4', device_experts=True)
  tokens, stats = generate(resident, prompt, 64, draft_tokens=3)

draft_tokens is at most 3: forward_many verifies up to four tokens. With graph=True (and
device_experts) forward, forward_many and mtp_step each replay CUDA graphs, with the same tokens.
"""
import numpy as np

from glm_vx.speculative import Stats, _choose, accept_sampled, probabilities, sample

from .resident import MANY_TOKENS


def generate(resident, prompt, max_new_tokens, *, draft_tokens=3, eos=(), temperature=0.0, rng=None,
             choose_draft=None, index_share=None, device_tokens=None):
    """(tokens, stats): greedy at temperature 0, else sampled from `rng`; resident.reset() first.

    choose_draft(logits, position, step), greedy only, replaces the drafts (tests); index_share
    defaults to the config's index_share_for_mtp_iteration. device_tokens (greedy, no
    choose_draft; default: when gpu/spawn's argmax_rows is built) picks every draft and verified
    token on the device and keeps the hidden states there, so a step downloads token ids, not
    logits; the tokens are the same."""
    prompt = [int(t) for t in prompt]
    if not prompt or max_new_tokens < 1 or not 1 <= draft_tokens < MANY_TOKENS:
        raise ValueError(f'need a prompt, max_new_tokens >= 1 and 1 <= draft_tokens <= {MANY_TOKENS - 1}')
    sampled = temperature > 0
    if sampled and (rng is None or choose_draft is not None):
        raise ValueError('sampling needs an rng and draws its own drafts')
    if not resident.mtp:
        raise ValueError('generate needs ResidentGLM(..., mtp=True)')
    if index_share is None:
        index_share = bool(resident.config.get('index_share_for_mtp_iteration', False))
    if device_tokens is None:
        device_tokens = resident.spawn_built('argmax_rows')
    device_tokens = bool(device_tokens) and not sampled and choose_draft is None
    choose_draft = choose_draft or (lambda logits, position, step: _choose(logits))
    stop = {int(t) for t in eos}
    stats = Stats()
    resident.reset()

    hiddens = []
    for token in prompt:
        logits, hidden = resident.forward_hidden(token)
        hiddens.append(hidden)
    for p in range(len(prompt) - 1):  # the MTP rows of the prompt: position p from (token p + 1, h_p)
        resident.mtp_step(prompt[p + 1], hiddens[p], p, head=False)
    out = [sample(probabilities(logits, temperature), rng) if sampled else _choose(logits)]
    hidden, position = hiddens[-1], len(prompt) - 1
    while len(out) < max_new_tokens and out[-1] not in stop:
        k = min(draft_tokens, max_new_tokens - len(out))
        start = resident.position
        if device_tokens:
            drafts, verified, verified_hidden = draft_and_verify(resident, out[-1], hidden, position, k, index_share)
        else:
            drafts, draft_probs, token, h = [], [], out[-1], hidden
            for j in range(k):
                draft_logits, h = resident.mtp_step(token, h, position + j, reuse_selection=index_share and j > 0)
                if sampled:
                    draft_probs.append(probabilities(draft_logits, temperature))
                    token = sample(draft_probs[-1], rng)
                else:
                    token = choose_draft(draft_logits, position + j + 2, j)
                drafts.append(token)
            all_logits, verified_hidden = resident.forward_many([out[-1]] + drafts)
            verified = [probabilities(l, temperature) if sampled else _choose(l) for l in all_logits]
        if sampled:
            accepted, last = accept_sampled(verified, draft_probs, drafts, rng)
        else:
            accepted = 0
            while accepted < k and drafts[accepted] == verified[accepted]:
                accepted += 1
            last = verified[accepted]
        stats.rounds += 1
        stats.drafted += k
        stats.accepted += accepted
        stats.accepted_per_round.append(accepted)
        resident.position = start + accepted + 1
        for i in range(accepted):  # the accepted drafts' MTP rows, from the model's hidden states
            resident.mtp_step(drafts[i], verified_hidden[i], position + 1 + i, head=False)
        for token in drafts[:accepted] + [last]:
            out.append(token)
            if token in stop or len(out) == max_new_tokens:
                break
        hidden, position = verified_hidden[accepted], start + accepted
    resident.position = min(resident.position, len(prompt) + len(out) - 1)  # as plain decoding leaves it
    return out, stats


def draft_and_verify(resident, token, hidden, position, k, index_share):
    """A greedy round's drafts and verify step (#63, item 8): k MTP drafts from `token` (at position + 1) and
    `hidden` (the model's hidden state at position), each chosen on the device, then forward_many of the token and
    the drafts; (drafts, verified tokens, verified hidden rows). On device inputs (resident.device_drafts()) the
    drafts stay on the device until the verify step reads them (mtp_step(draft_slot=), forward_many(drafts=)), so
    the round uploads nothing and waits for the device once; else each draft is read back as it is chosen. The
    tokens are the same."""
    r, token = resident, int(token)
    if k and r.device_drafts():
        h = hidden
        for j in range(k):
            h = r.mtp_step(token if j == 0 else None, h, position + j, reuse_selection=index_share and j > 0,
                           greedy=True, token_slot=j if j > 0 else None, draft_slot=j + 1)[1]
        verified, verified_hidden, drafts = r.forward_many([token], greedy=True, drafts=k)
        return drafts, [int(v) for v in verified], verified_hidden
    drafts, t, h = [], token, hidden
    for j in range(k):
        t, h = r.mtp_step(t, h, position + j, reuse_selection=index_share and j > 0, greedy=True)
        drafts.append(int(t))
    verified, verified_hidden = r.forward_many([token] + drafts, greedy=True)
    return drafts, [int(v) for v in verified], verified_hidden


def greedy(resident, prompt, max_new_tokens, *, eos=()):
    """Plain greedy decoding on the resident model, for comparison; resident.reset() first."""
    resident.reset()
    for token in prompt:
        logits = resident.forward(int(token))
    out = [_choose(logits)]
    stop = {int(t) for t in eos}
    while len(out) < max_new_tokens and out[-1] not in stop:
        out.append(_choose(resident.forward(out[-1])))
    return out


class Speculator:
    """generate()'s greedy loop a step at a time, for a server (#63, item 8): the MTP state (the last hidden state, its
    position) lives here between steps. begin(prompt, hiddens) runs the MTP layer over the prompt's positions (from
    the model's hidden state at each: arrays, or device rows), then each step(token, budget) drafts up to
    draft_tokens tokens from `token` (the last emitted one), verifies them with the token in one forward_many, and
    returns the accepted drafts and the model's own next token: at most `budget` tokens, as generate() emits them.
    The tokens are generate()'s, which are greedy decoding's. Every rank of a tensor-parallel job holding its own
    Speculator over its own resident makes the same choices, since the verified tokens are the same on every rank."""

    def __init__(self, resident, draft_tokens=3, index_share=None):
        if not 1 <= draft_tokens < MANY_TOKENS:
            raise ValueError(f'1 <= draft_tokens <= {MANY_TOKENS - 1}')
        if not resident.mtp:
            raise ValueError('Speculator needs ResidentGLM(..., mtp=True)')
        self.resident, self.draft_tokens = resident, int(draft_tokens)
        if index_share is None:
            index_share = bool(resident.config.get('index_share_for_mtp_iteration', False))
        self.index_share = bool(index_share)
        self.stats = Stats()
        self.hidden = self.position = None

    def begin(self, prompt, hiddens):
        """The MTP rows of the prompt (position p from token p + 1 and the hidden state at p), after the model has
        run the prompt; hiddens[p] is the model's final hidden state at prompt position p."""
        for p in range(len(prompt) - 1):
            self.resident.mtp_step(int(prompt[p + 1]), hiddens[p], p, head=False)
        self.hidden, self.position = hiddens[len(prompt) - 1], len(prompt) - 1

    def step(self, token, budget):
        """The next tokens after `token`, at most `budget` (>= 1) of them: the accepted drafts, then the model's
        greedy choice after them (fewer when budget cuts them off)."""
        r = self.resident
        k = max(0, min(self.draft_tokens, budget - 1))
        if k and self.position == 0 and r.device_drafts():
            # A one-token prompt: a draft at position 0 has no device inputs (mtp_step(draft_slot=) needs a position
            # > 0), so the MTP layer's row at 0 is written alone and this step is a plain one.
            r.mtp_step(int(token), self.hidden, 0, head=False)
            k = 0
        if k == 0:  # one token left: a plain step
            verified, verified_hidden = r.forward_many([int(token)], greedy=True)
            self.hidden, self.position = verified_hidden[0], self.position + 1
            return [int(verified[0])]
        start = r.position
        drafts, verified, verified_hidden = draft_and_verify(r, token, self.hidden, self.position, k, self.index_share)
        accepted = 0
        while accepted < k and drafts[accepted] == verified[accepted]:
            accepted += 1
        self.stats.rounds += 1
        self.stats.drafted += k
        self.stats.accepted += accepted
        self.stats.accepted_per_round.append(accepted)
        r.position = start + accepted + 1
        for i in range(accepted):
            r.mtp_step(drafts[i], verified_hidden[i], self.position + 1 + i, head=False)
        self.hidden, self.position = verified_hidden[accepted], start + accepted
        return (drafts[:accepted] + [verified[accepted]])[:budget]


class PromptRows:
    """The MTP layer's rows for a prompt as the model takes it, then a Speculator after it (#63, item 8).

    - chunk(tokens), after each prefill_chunk of the prompt: the MTP rows whose next token is now known run at once,
      the chunk's in one mtp_prefill_chunk (prefill_chunk's kernels), not one mtp_step a token. A prompt in chunks of
      N tokens costs one mtp_step and one mtp_prefill_chunk a chunk.
    - token(token, hidden), after the model takes one prompt token: hidden is its final hidden state (an array).
    - speculator(K): runs the rows still owed, one mtp_step each, and returns a Speculator ready for step().

    Rank 0's ResidentSequenceModel and every follower of a tensor-parallel job (tp_serve.replay) keep one over their
    own ResidentGLM and make the same calls, so their launches and collectives match."""

    def __init__(self, resident):
        self.resident, self.tokens = resident, []
        self.pending = []  # (position, hidden): MTP rows not run yet, the token after each not known when it came

    def _run_pending(self, keep_last):
        owed = self.pending[:-1] if keep_last else self.pending
        for position, hidden in owed:
            self.resident.mtp_step(self.tokens[position + 1], hidden, position, head=False)
        self.pending = self.pending[-1:] if keep_last else []

    def chunk(self, token_ids):
        r, tokens = self.resident, [int(t) for t in token_ids]
        start, count = len(self.tokens), len(tokens)
        rows = r.prefill_hidden_rows(count)  # before anything else runs: prefill_chunk's last rows
        last = np.frombuffer(rows.view((r.hidden,), offset=(count - 1) * r.hidden * 4).download(), np.float32).copy()
        self.tokens += tokens
        self._run_pending(keep_last=False)  # the rows before this chunk come first: the chunk's rows attend to them
        if count > 1:
            r.mtp_prefill_chunk(tokens[1:], rows, start)
        self.pending = [(start + count - 1, last)]

    def token(self, token_id, hidden):
        self.tokens.append(int(token_id))
        self.pending.append((len(self.tokens) - 1, hidden))

    def speculator(self, draft_tokens):
        if not self.pending:
            raise ValueError('PromptRows.speculator: no prompt yet')
        self._run_pending(keep_last=True)
        spec = Speculator(self.resident, draft_tokens=draft_tokens)
        (spec.position, spec.hidden), = self.pending
        return spec
