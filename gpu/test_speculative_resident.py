"""MTP speculative decoding on a ResidentGLM (gpu/speculative.py, #16) under the CPU SIMT emulator:
the MTP layer on the device against glm_vx.speculative.MTPDrafter, and generate() against plain
greedy decoding on the same resident model, tokens and cache rows bit for bit."""
import numpy as np
import pytest

from glm_vx.backend import NumpyBackend
from glm_vx.model import GlmMoeDsaModel, tiny_weights
from glm_vx.speculative import MTPDrafter
from glm_vx.tiny import tiny_config
from gpu import speculative
from gpu.resident import ResidentGLM
from gpu.test_resident_many import device_rows
from gpu.testing.context import Context

PROMPT = [3, 17, 5, 5, 9, 200]  # past index_topk = 4: sparse selections


def mtp_model(seed=3, **overrides):
    config = dict(tiny_config(), index_n_heads=16, num_nextn_predict_layers=1, **overrides)
    weights = tiny_weights(config, seed=seed, mtp=True)
    for w in weights.values():
        w.flags.writeable = False
    return GlmMoeDsaModel(config, weights, NumpyBackend())


@pytest.fixture(scope='module')
def model():
    return mtp_model()


def resident_of(model, **options):
    return ResidentGLM(model, ctx=Context(), max_tokens=32, mtp=True, **options)


def test_the_mtp_layer_on_the_device_is_the_cpu_ones(model):
    cache, hiddens = model.new_cache(), []
    for t in PROMPT:
        hiddens.append(model.forward_hidden(t, cache)[1])
    drafter = MTPDrafter(model, index_share=False)
    resident = resident_of(model)
    try:
        for p in range(len(PROMPT) - 1):
            want_logits, want_hidden = drafter.step(PROMPT[p + 1], hiddens[p], p)
            got_logits, got_hidden = resident.mtp_step(PROMPT[p + 1], hiddens[p], p)
            np.testing.assert_allclose(got_hidden, want_hidden, rtol=2e-5, atol=2e-5)
            np.testing.assert_allclose(got_logits, want_logits, rtol=2e-5, atol=2e-5)
    finally:
        resident.close()


GRAPH = dict(graph=True, device_topk=True, device_experts=True)


def test_the_mtp_layer_under_graph_is_the_eager_ones(model):
    # Each graph (full indexer, reused selection) runs eagerly, is captured, then replayed.
    steps = [(0, False), (1, False), (2, True), (3, False), (4, True), (5, True), (6, False), (7, True)]
    rng = np.random.default_rng(7)
    hiddens = [rng.standard_normal(model.hidden).astype(np.float32) for _ in steps]
    results = []
    for options in (dict(device_experts=True), GRAPH):
        resident = resident_of(model, **options)
        try:
            results.append([resident.mtp_step(PROMPT[p % len(PROMPT)], h, p, reuse_selection=reuse)
                            for (p, reuse), h in zip(steps, hiddens)])
            # Graphs by (reuse, short): the full indexer within index_topk 4 (positions 0, 1, 3: eager,
            # captured, replayed), past it (6: eager), and the reused selection (2, 4, 5, 7) (#43).
            assert resident.replays == (5 if resident.graph else 0)
        finally:
            resident.close()
    for (want_logits, want_hidden), (logits, hidden) in zip(*results):
        np.testing.assert_array_equal(logits.view(np.uint32), want_logits.view(np.uint32))
        np.testing.assert_array_equal(hidden.view(np.uint32), want_hidden.view(np.uint32))


@pytest.mark.parametrize('index_share', [False, True])
def test_generation_under_graph_is_greedy_decoding(model, index_share):
    want, want_rows, want_position = plain(model, PROMPT, 10, device_experts=True)
    got, rows, position, stats = speculated(model, PROMPT, 10, draft_tokens=3, index_share=index_share, **GRAPH)
    assert got == want and position == want_position and stats.rounds >= 3
    assert_rows_equal({key: v for key, v in rows.items() if key[1] < model.n_layers}, want_rows)


@pytest.mark.parametrize('graph', [False, True])
def test_greedy_steps_choose_on_the_device_what_the_logits_give(model, graph):
    # mtp_step and forward_many with greedy=True: numpy.argmax of the logits they return otherwise,
    # and a device hidden row in place of the downloaded one changes nothing.
    results = []
    for greedy in (False, True):
        resident = resident_of(model, **(GRAPH if graph else dict(device_experts=True)))
        try:
            for t in PROMPT:
                logits, hidden = resident.forward_hidden(t)
            got = [resident.forward_many([1, 2, 3], greedy=greedy)]
            h = got[0][1][2]  # the last position's hidden state: a device row or an array
            for j in range(3):  # each graph eager, captured, replayed
                got.append(resident.mtp_step(PROMPT[j], h, len(PROMPT) + j, greedy=greedy))
                h = got[-1][1]
            assert resident.launches.get('argmax_rows', 0) == (4 if greedy else 0)
            results.append([(first, None if greedy else second) for first, second in got])
        finally:
            resident.close()
    (want_many, _), *want_steps = results[0]
    (many, _), *steps = results[1]
    np.testing.assert_array_equal(many, np.argmax(want_many, axis=1))
    assert [t for t, _ in steps] == [int(np.argmax(l)) for l, _ in want_steps]


@pytest.mark.parametrize('graph', [False, True])
def test_device_tokens_generate_the_host_ones(model, graph):
    options = GRAPH if graph else dict(device_experts=True)
    host = speculated(model, PROMPT, 10, draft_tokens=3, device_tokens=False, **options)
    device = speculated(model, PROMPT, 10, draft_tokens=3, device_tokens=True, **options)
    assert device[0] == host[0] and device[2] == host[2]
    assert device[3].accepted_per_round == host[3].accepted_per_round
    assert_rows_equal(device[1], host[1])  # the MTP layer's rows too


def plain(model, prompt, new, eos=(), **options):
    resident = resident_of(model, **options)
    try:
        tokens = speculative.greedy(resident, prompt, new, eos=eos)
        return tokens, device_rows(resident, resident.position), resident.position
    finally:
        resident.close()


def speculated(model, prompt, new, *, graph=False, device_topk=True, device_experts=False, **options):
    resident = resident_of(model, graph=graph, device_topk=device_topk, device_experts=device_experts)
    try:
        tokens, stats = speculative.generate(resident, prompt, new, **options)
        return tokens, device_rows(resident, resident.position), resident.position, stats
    finally:
        resident.close()


def assert_rows_equal(got, want):
    assert got.keys() == want.keys()
    for key in want:
        np.testing.assert_array_equal(got[key].view(np.uint32), want[key].view(np.uint32), err_msg=str(key))


@pytest.mark.parametrize('k', [1, 3, 5])  # 5: SGLang's GLM-5.3 MTP drafts (MANY_TOKENS 8, #63 item 8)
def test_greedy_generation_is_the_residents_greedy_decoding(model, k):
    want, want_rows, want_position = plain(model, PROMPT, 8)
    got, rows, position, stats = speculated(model, PROMPT, 8, draft_tokens=k)
    assert got == want and position == want_position
    assert_rows_equal({key: v for key, v in rows.items() if key[1] < model.n_layers}, want_rows)
    assert stats.rounds >= 1


@pytest.mark.parametrize('wrong_from', [0, 1, 3])
def test_forced_drafts_take_every_acceptance_path(model, wrong_from):
    want, want_rows, want_position = plain(model, PROMPT, 9)

    def choose(logits, position, step):
        i = position - len(PROMPT)
        if i >= len(want):
            return 0
        return want[i] if step < wrong_from else (want[i] + 1) % 256

    got, rows, position, stats = speculated(model, PROMPT, 9, draft_tokens=3, choose_draft=choose)
    assert got == want and position == want_position
    assert all(a == min(wrong_from, 3) for a in stats.accepted_per_round[:-1])
    assert_rows_equal({key: v for key, v in rows.items() if key[1] < model.n_layers}, want_rows)


def test_a_stop_token_inside_accepted_drafts_ends_like_greedy(model):
    free, _, _ = plain(model, PROMPT, 8)
    assert len(set(free[:4])) == 4
    want, want_rows, want_position = plain(model, PROMPT, 8, eos=[free[2]])

    def choose(logits, position, step):
        i = position - len(PROMPT)
        return free[i] if i < len(free) else 0

    got, rows, position, _ = speculated(model, PROMPT, 8, draft_tokens=3, eos=[free[2]], choose_draft=choose)
    assert got == want and got[-1] == free[2] and position == want_position
    assert_rows_equal({key: v for key, v in rows.items() if key[1] < model.n_layers}, want_rows)


def test_sampling_is_reproducible_and_in_the_vocabulary(model):
    runs = [speculated(model, PROMPT, 6, draft_tokens=2, temperature=1.0, rng=np.random.default_rng(4))[0]
            for _ in range(2)]
    assert runs[0] == runs[1] and all(0 <= t < 256 for t in runs[0])


def test_limits(model):
    resident = resident_of(model)
    try:
        with pytest.raises(ValueError, match='draft_tokens'):
            speculative.generate(resident, PROMPT, 4, draft_tokens=8)
        with pytest.raises(ValueError, match='rng'):
            speculative.generate(resident, PROMPT, 4, temperature=1.0)
    finally:
        resident.close()
    plain_resident = ResidentGLM(model, ctx=Context(), max_tokens=32)
    try:
        with pytest.raises(ValueError, match='mtp'):
            speculative.generate(plain_resident, PROMPT, 4)
        with pytest.raises(ValueError, match='mtp'):
            plain_resident.mtp_step(1, np.zeros(model.hidden, np.float32), 0)
    finally:
        plain_resident.close()
    with pytest.raises(ValueError, match='num_nextn_predict_layers'):
        no_mtp = dict(tiny_config(), index_n_heads=16)
        ResidentGLM(GlmMoeDsaModel(no_mtp, tiny_weights(no_mtp), NumpyBackend()), ctx=Context(), mtp=True)


def test_the_mtp_layer_on_two_ranks_is_one_gpus(model):
    # Tensor parallelism (#63, item 8): the MTP layer split as any MoE layer (its heads, its experts' columns, the
    # sums), eh_proj and its norms replicated, lm_head's vocabulary rows gathered (the greedy draft: the ranks'
    # argmax pairs). Both ranks agree, near one GPU's.
    from gpu.testing.collective import LocalJob, run_ranks
    from gpu.tp import TensorParallel

    def steps(resident):
        out = []
        for t in PROMPT[:-1]:
            resident.forward(t, logits=False)
        hidden = resident.forward_hidden(PROMPT[-1])[1]
        p = len(PROMPT) - 1
        logits, draft_hidden = resident.mtp_step(PROMPT[-1], hidden, p)
        token, _ = resident.mtp_step(PROMPT[-1], hidden, p, greedy=True)
        out.append((logits, draft_hidden, token))
        return out

    one = resident_of(model)
    try:
        want = steps(one)
    finally:
        one.close()
    job = LocalJob(2)

    def rank_main(rank):
        resident = ResidentGLM(model, ctx=Context(), max_tokens=32, mtp=True, tp=TensorParallel(rank, 2, job.member(rank)))
        try:
            return steps(resident)
        finally:
            resident.close()
    ranks = run_ranks(job, rank_main)
    for (l0, h0, t0), (l1, h1, t1) in zip(ranks[0], ranks[1]):
        np.testing.assert_array_equal(l1.view(np.uint32), l0.view(np.uint32))
        assert t0 == t1
    for (logits, hidden, token), (want_logits, want_hidden, want_token) in zip(ranks[0], want):
        np.testing.assert_allclose(hidden, want_hidden, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(logits, want_logits, rtol=2e-5, atol=2e-5)
        assert token == want_token == int(np.argmax(want_logits))


@pytest.mark.parametrize('k', [1, 3])
def test_speculative_greedy_on_two_ranks_is_their_greedy_decoding(model, k):
    # MTP under tensor parallelism (#63, item 8), every rank running the same generate() (SPMD, as validation/tp_real
    # runs its ranks): the MTP layer drafts, forward_many verifies on split ranks, and the tokens are plain greedy
    # decoding's on the same two ranks; both ranks agree.
    from gpu.testing.collective import LocalJob, run_ranks
    from gpu.tp import TensorParallel
    results = {}
    for spec in (False, True):
        job = LocalJob(2)

        def rank_main(rank):
            resident = ResidentGLM(model, ctx=Context(), max_tokens=32, mtp=True, tp=TensorParallel(rank, 2, job.member(rank)))
            try:
                if spec:
                    tokens, stats = speculative.generate(resident, PROMPT, 8, draft_tokens=k)
                    return tokens, stats.accepted, stats.drafted
                return speculative.greedy(resident, PROMPT, 8), 0, 0
            finally:
                resident.close()
        results[spec] = run_ranks(job, rank_main)
    assert results[True][0][0] == results[True][1][0]
    assert results[True][0][0] == results[False][0][0]
    assert results[True][0][2] > 0  # drafts were verified


@pytest.mark.parametrize('k', [1, 3])
def test_the_speculator_a_step_at_a_time_is_generate(model, k):
    # Speculator (the server's form, #63 item 8): begin() after the prompt, step() until the budget; the tokens are
    # generate()'s (greedy decoding's).
    resident = resident_of(model)
    try:
        want, _ = speculative.generate(resident, PROMPT, 9, draft_tokens=k)
        resident.reset()
        hiddens = []
        for t in PROMPT[:-1]:
            hiddens.append(resident.forward_hidden(t)[1])
        logits, h = resident.forward_hidden(PROMPT[-1])
        hiddens.append(h)
        out = [int(np.argmax(logits))]
        spec = speculative.Speculator(resident, draft_tokens=k)
        spec.begin(PROMPT, hiddens)
        while len(out) < 9:
            out += spec.step(out[-1], 9 - len(out))
        assert out == want
        assert spec.stats.drafted > 0
    finally:
        resident.close()


@pytest.mark.parametrize('rows', [0, 3])
def test_the_sequence_model_serves_greedy_requests_speculatively(model, rows):
    # ResidentGLM(mtp_drafts=2): ResidentSequenceModel keeps the prompt's hidden states (prefill_token, or
    # prefill_chunk's rows with prefill_rows), then speculative_tokens decodes; the tokens are greedy decoding's.
    from gpu.resident import ResidentSequenceModel
    plain = resident_of(model)
    try:
        want = speculative.greedy(plain, PROMPT, 9)
    finally:
        plain.close()
    resident = resident_of(model, mtp_drafts=2, prefill_rows=rows)
    try:
        sequence = ResidentSequenceModel(model, resident)
        assert callable(getattr(sequence, 'speculative_tokens', None)) and not sequence.greedy_ahead
        cache = sequence.new_cache()
        if rows:
            sequence.prefill_tokens(PROMPT[:-1], cache)
        else:
            for t in PROMPT[:-1]:
                sequence.prefill_token(t, cache)
        out = [sequence.forward_greedy(PROMPT[-1], cache)]
        while len(out) < 9:
            out += sequence.speculative_tokens(out[-1], cache, 9 - len(out))
        assert out == want
    finally:
        resident.close()


def test_two_ranks_serve_speculatively_through_the_lockstep(model):
    # The server under tensor parallelism with mtp_drafts (#63, item 8): rank 0's ResidentSequenceModel over a
    # tp_serve.Lockstep sends V for each speculative step, and rank 1 replays rank 0's lines (tp_serve.replay) with
    # its own Speculator; two requests (R between them). The tokens are greedy decoding's on the same two ranks.
    import queue
    import threading
    from gpu import tp_serve
    from gpu.resident import ResidentSequenceModel
    from gpu.testing.collective import LocalJob, run_ranks
    from gpu.tp import TensorParallel

    job = LocalJob(2)

    def greedy_main(rank):
        resident = ResidentGLM(model, ctx=Context(), max_tokens=32, mtp=True, tp=TensorParallel(rank, 2, job.member(rank)))
        try:
            return speculative.greedy(resident, PROMPT, 9)
        finally:
            resident.close()
    want = run_ranks(job, greedy_main)[0]

    job, lines = LocalJob(2), queue.Queue()

    class Follower:
        class stdin:
            write, flush = staticmethod(lines.put), staticmethod(lambda: None)

        def poll(self):
            return None

    def serve_main(rank):
        resident = ResidentGLM(model, ctx=Context(), max_tokens=32, mtp=True, mtp_drafts=2, prefill_rows=3,
                               tp=TensorParallel(rank, 2, job.member(rank)))
        try:
            if rank:
                tp_serve.replay(resident, iter(lines.get, None))
                return None
            step = tp_serve.Lockstep(resident, None, [Follower()])
            try:
                sequence, served = ResidentSequenceModel(model, step), []
                for n in (9, 5):
                    cache = sequence.new_cache()
                    sequence.prefill_tokens(PROMPT[:-1], cache)
                    out = [sequence.forward_greedy(PROMPT[-1], cache)]
                    while len(out) < n:
                        out += sequence.speculative_tokens(out[-1], cache, n - len(out))
                    served.append(out)
                return served
            finally:
                step._closed = True
                lines.put(b'Q\n')
        finally:
            resident.close()
    served = run_ranks(job, serve_main)[0]
    assert served == [want, want[:5]]


def fp8_mtp_model(seed=5, ranks=2):
    # mtp_model with every split Linear's slice on 128-wide FP8 scale blocks (gpu/test_tp.aligned_fp8_model's shapes),
    # its Linears block-FP8 as GLM-5.3's checkpoint (lm_head, the router and the norms unquantized).
    from glm_vx.quant import BlockFP8Weights
    from validation.write_checkpoint import UNQUANTIZED, fp8_quantize
    config = dict(tiny_config(), index_n_heads=16, num_nextn_predict_layers=1, hidden_size=128,
                  num_attention_heads=2 * ranks, num_key_value_heads=2 * ranks, qk_nope_head_dim=64, qk_rope_head_dim=64,
                  qk_head_dim=128, v_head_dim=64, kv_lora_rank=128, index_head_dim=64, intermediate_size=128 * ranks,
                  moe_intermediate_size=128 * ranks)
    weights = tiny_weights(config, seed=seed, mtp=True)
    linears = {name[:-len('.weight')]: fp8_quantize(w) for name, w in weights.items()
               if w.ndim == 2 and name.endswith('.weight') and not any(u in name for u in UNQUANTIZED)}
    rest = {n: w for n, w in weights.items() if n[:-len('.weight')] not in linears}
    return GlmMoeDsaModel(config, BlockFP8Weights(rest, linears), NumpyBackend())


def test_speculative_greedy_on_two_ranks_with_the_served_options():
    # MTP under TP with graphs, device experts, cvt FP8 kernels, the folded shared expert and x4 matvecs (the served
    # options, #63 item 8): speculative greedy gives plain greedy's tokens on the same two ranks, and they agree.
    from gpu.testing.collective import LocalJob, run_ranks
    from gpu.tp import TensorParallel
    model = fp8_mtp_model()
    options = dict(device_experts=True, fp8_kernels='cvt', fold_shared=True, graph=True, fused_attention=True,
                   mla_kernel='chunks', matvec_kernels='x4')
    results = {}
    for spec in (False, True):
        job = LocalJob(2)

        def rank_main(rank):
            resident = ResidentGLM(model, ctx=Context(), max_tokens=32, mtp=True,
                                   tp=TensorParallel(rank, 2, job.member(rank)), **options)
            try:
                if spec:
                    tokens, stats = speculative.generate(resident, PROMPT, 8, draft_tokens=2)
                    return tokens, stats.drafted
                return speculative.greedy(resident, PROMPT, 8), 0
            finally:
                resident.close()
        results[spec] = run_ranks(job, rank_main)
    assert results[True][0][0] == results[True][1][0] == results[False][0][0]
    assert results[True][0][1] > 0


def test_the_mtp_layers_prompt_rows_in_a_chunk_are_mtp_steps():
    # mtp_prefill_chunk (#63 item 8, a prompt's MTP rows with prefill_chunk's kernels): the MTP layer's cache rows are
    # what mtp_step(head=False) writes a token at a time, from the same hidden states, up to rounding.
    model = mtp_model()
    caches = []
    for chunked in (False, True):
        resident = resident_of(model, prefill_rows=8)
        try:
            resident.prefill_chunk(PROMPT)
            rows = resident.prefill_hidden_rows(len(PROMPT))
            if chunked:
                resident.mtp_prefill_chunk(PROMPT[1:], rows, 0)
            else:
                hiddens = np.frombuffer(rows.view((len(PROMPT) * resident.hidden,)).download(),
                                        np.float32).reshape(len(PROMPT), resident.hidden)
                for p in range(len(PROMPT) - 1):
                    resident.mtp_step(PROMPT[p + 1], hiddens[p].copy(), p, head=False)
            n = len(PROMPT) - 1
            layer = model.n_layers
            caches.append([np.frombuffer(cache.download(), cache_dtype(cache)).reshape(cache.shape)[:n].astype(np.float32)
                           for cache in (resident.latents[layer], resident.rope_keys[layer])])
        finally:
            resident.close()
    for stepped, chunked in zip(*caches):
        np.testing.assert_allclose(chunked, stepped, rtol=2e-5, atol=2e-5)
        assert np.abs(stepped).max() > 0


def cache_dtype(cache):
    return np.float32 if str(getattr(cache, 'dtype', 'float32')) == 'float32' else np.uint16


@pytest.mark.parametrize('prompt', [PROMPT, PROMPT + [11, 2, 30, 4, 8]])
def test_prompt_rows_in_chunks_then_the_speculator_give_greedy_tokens(model, prompt):
    # PromptRows (#63 item 8): the prompt in chunks of 3 tokens but the last (chunk), the last token alone (token),
    # then the Speculator; the tokens are greedy decoding's.
    plain = resident_of(model)
    try:
        want = speculative.greedy(plain, prompt, 7)
    finally:
        plain.close()
    resident = resident_of(model, prefill_rows=3)
    try:
        rows = speculative.PromptRows(resident)
        for s in range(0, len(prompt) - 1, 3):
            chunk = prompt[s:min(s + 3, len(prompt) - 1)]
            resident.prefill_chunk(chunk)
            rows.chunk(chunk)
        logits, hidden = resident.forward_hidden(prompt[-1])
        rows.token(prompt[-1], hidden)
        out = [int(np.argmax(logits))]
        spec = rows.speculator(2)
        while len(out) < 7:
            out += spec.step(out[-1], 7 - len(out))
        assert out == want
        assert resident.launches.get('concat_rows', 0) > 0
    finally:
        resident.close()


@pytest.mark.parametrize('ranks', [1, 2])
def test_a_round_on_device_inputs_is_the_host_round(ranks):
    # device_drafts (#63, item 8): MTP rounds whose inputs are made on the device and whose drafts stay there
    # (rows_inputs, token_next; mtp_step(draft_slot=), forward_many(drafts=)) give the host rounds' tokens and
    # acceptance, round for round, on one GPU and on two ranks with the served options; a round then uploads
    # nothing. The selection is reused after a round's first draft, past index_topk (count_row).
    from gpu.testing.collective import LocalJob, run_ranks
    from gpu.tp import TensorParallel
    if ranks == 1:
        model, options = mtp_model(), GRAPH
    else:
        model = fp8_mtp_model()
        options = dict(device_experts=True, fp8_kernels='cvt', fold_shared=True, graph=True, fused_attention=True,
                       mla_kernel='chunks', matvec_kernels='x4')
    results = {}
    for device in (False, True):
        job = LocalJob(ranks) if ranks > 1 else None

        def rank_main(rank):
            tp = TensorParallel(rank, ranks, job.member(rank)) if job else None
            resident = ResidentGLM(model, ctx=Context(), max_tokens=32, mtp=True, tp=tp, **options)
            resident.mtp_device_inputs = device
            try:
                assert resident.device_drafts() == device
                tokens, stats = speculative.generate(resident, PROMPT, 10, draft_tokens=3, index_share=True)
                return tokens, stats.accepted_per_round
            finally:
                resident.close()
        results[device] = run_ranks(job, rank_main) if job else [rank_main(0)]
    assert results[True] == results[False]
    assert len(results[True][0][1]) >= 2  # several rounds
