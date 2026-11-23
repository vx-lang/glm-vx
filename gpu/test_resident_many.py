"""ResidentGLM.forward_many (MTP verification, #16) under the CPU SIMT emulator: one to four tokens
as one step give, bit for bit, what forward() gives one token at a time: logits, the final hidden
state, the device caches, and so every later step."""
import numpy as np
import pytest

from gpu.resident import ResidentGLM
from gpu.test_resident import TOKENS, build, fp8_model
from gpu.testing.context import Context

PREFIX = TOKENS[:6]  # past index_topk = 4: the selections are sparse


def device_rows(resident, upto):
    out = {}
    for layer in range(resident.model.n_layers):
        for name, caches, width in (('latents', resident.latents, resident.rank),
                                    ('rope_keys', resident.rope_keys, resident.rot),
                                    ('index_keys', resident.index_keys, resident.index_dim)):
            if caches[layer] is not None:
                out[name, layer] = np.frombuffer(caches[layer].download(), np.float32).reshape(-1, width)[:upto].copy()
    return out


def run(model, step, ctx=Context, **options):
    """(one at a time, forward_many) on two residents of `model`: logits, the next token's logits, caches."""
    results = []
    for many in (False, True):
        resident = ResidentGLM(model, ctx=ctx(), max_tokens=32, **options)
        try:
            for t in PREFIX:
                resident.forward(t, logits=False)
            if many:
                logits, hidden = resident.forward_many(step)
                assert hidden.shape == (len(step), resident.hidden)
            else:
                logits = np.stack([resident.forward(t) for t in step])
            after = resident.forward(TOKENS[-1])
            results.append((logits, after, device_rows(resident, len(PREFIX) + len(step) + 1), dict(resident.launches)))
        finally:
            resident.close()
    return results


def assert_same(results):
    (logits, after, caches, _), (many_logits, many_after, many_caches, _) = results
    np.testing.assert_array_equal(many_logits.view(np.uint32), logits.view(np.uint32))
    np.testing.assert_array_equal(many_after.view(np.uint32), after.view(np.uint32))
    assert caches.keys() == many_caches.keys()
    for key in caches:
        np.testing.assert_array_equal(many_caches[key].view(np.uint32), caches[key].view(np.uint32), err_msg=str(key))


@pytest.mark.parametrize('count', [1, 2, 4])
def test_float32_tokens_as_one_step(count):
    assert_same(run(build(seed=3), TOKENS[6:6 + count]))


def test_fp8_x4_six_tokens_read_each_weight_once_a_slab_of_four():
    # Past four tokens (MANY_TOKENS 8, #63 item 8) the 4-vector kernels take slabs of four rows: still forward()'s bits.
    model, _ = fp8_model(31, hidden_size=144, moe_intermediate_size=144)
    results = run(model, (TOKENS[6:] + TOKENS[:3])[:6], fp8_kernels='x4', device_experts=True)
    assert_same(results)


@pytest.mark.parametrize('device_experts', [False, True])
@pytest.mark.parametrize('kernels', ['hand', 'x4'])
def test_fp8_tokens_as_one_step(kernels, device_experts):
    model, _ = fp8_model(31, hidden_size=144, moe_intermediate_size=144)
    results = run(model, TOKENS[6:10], fp8_kernels=kernels, device_experts=device_experts)
    assert_same(results)
    launches = results[1][3]
    if kernels == 'x4':
        assert launches.get('fp8_matvec4_rows', 0) > 0  # the projections read each weight once
    else:
        assert 'fp8_matvec4_rows' not in launches


def test_hidden_is_the_final_norm_of_each_position():
    model = build(seed=5)
    resident = ResidentGLM(model, ctx=Context(), max_tokens=32)
    try:
        for t in PREFIX:
            resident.forward(t, logits=False)
        logits, hidden = resident.forward_many(TOKENS[6:9])
    finally:
        resident.close()
    cache = model.new_cache()
    for t in PREFIX:
        model.forward(t, cache)
    for i, t in enumerate(TOKENS[6:9]):
        want_logits, want_hidden = model.forward_hidden(t, cache)
        np.testing.assert_allclose(hidden[i], want_hidden, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(logits[i], want_logits, rtol=2e-5, atol=2e-5)


def test_limits():
    model = build(seed=3)
    resident = ResidentGLM(model, ctx=Context(), max_tokens=8)
    try:
        with pytest.raises(ValueError, match='1 to 8'):
            resident.forward_many([])
        with pytest.raises(ValueError, match='1 to 8'):
            resident.forward_many(list(range(1, 10)))
        for t in TOKENS[:6]:
            resident.forward(t, logits=False)
        with pytest.raises(ValueError, match='max_tokens'):
            resident.forward_many([1, 2, 3])
        assert resident.position == 6
    finally:
        resident.close()


GRAPH = dict(graph=True, device_topk=True, device_experts=True)
GROUPS = [2, 2, 2, 3]  # count 2 runs eagerly, is captured, then replayed; count 3 is a graph of its own


def graph_run(model, many, ctx=Context, **options):
    """Logits of every position after PREFIX, the next token's, the caches and the replays, on a
    graph=True resident: forward_many in GROUPS, or forward one token at a time."""
    steps = (TOKENS[6:] + TOKENS[:3])[:sum(GROUPS)]
    resident = ResidentGLM(model, ctx=ctx(), max_tokens=32, **GRAPH, **options)
    try:
        for t in PREFIX:
            resident.forward(t, logits=False)
        if many:
            logits, at = [], 0
            for n in GROUPS:
                logits.append(resident.forward_many(steps[at:at + n])[0])
                at += n
            logits = np.concatenate(logits)
        else:
            logits = np.stack([resident.forward(t) for t in steps])
        replays = resident.replays
        after = resident.forward(TOKENS[-1])
        return logits, after, device_rows(resident, len(PREFIX) + len(steps) + 1), replays
    finally:
        resident.close()


@pytest.mark.parametrize('options', [dict(), dict(fused_attention=True, mla_kernel='chunks')], ids=['split', 'chunks'])
def test_graph_steps_are_forward_under_graph(options):
    model = build(seed=3)
    want, got = graph_run(model, False, **options), graph_run(model, True, **options)
    assert_same([want[:3] + ({},), got[:3] + ({},)])
    # PREFIX: positions 0-3 fit in index_topk 4, the short step graph (#43): eager, a capture, two
    # replays; positions 4-5 the long one: eager, a capture. Then counts 2 (eager, capture, replay) and 3
    # (eager).
    assert got[3] == len(PREFIX) - 2 + 2


def test_graph_fp8_x4_steps_are_forward_under_graph():
    model, _ = fp8_model(31, hidden_size=144, moe_intermediate_size=144)
    want, got = graph_run(model, False, fp8_kernels='x4'), graph_run(model, True, fp8_kernels='x4')
    assert_same([want[:3] + ({},), got[:3] + ({},)])


@pytest.mark.parametrize('greedy,kernels', [(False, 'hand'), (True, 'hand'), (False, 'x4')])
def test_two_ranks_tokens_as_one_step(greedy, kernels):
    # Tensor parallelism (#63, item 8: MTP's verification): each row's sums over the ranks after attention and the FFN
    # (_tp_sum, forward()'s), each rank's vocabulary rows gathered (greedy: the ranks' argmax pairs a row). Bit for
    # bit what two-rank forward() gives a token at a time, and the ranks agree.
    from gpu.testing.collective import LocalJob, run_ranks
    from gpu.tp import TensorParallel
    model = build(seed=3)
    step = TOKENS[6:9]
    results = {}
    for many in (False, True):
        job = LocalJob(2)

        def rank_main(rank):
            resident = ResidentGLM(model, ctx=Context(), max_tokens=32, tp=TensorParallel(rank, 2, job.member(rank)),
                                   matvec_kernels=kernels)
            try:
                for t in PREFIX:
                    resident.forward(t, logits=False)
                if many:
                    out = resident.forward_many(step, greedy=greedy)[0]
                else:
                    out = [resident.forward(t, logits='greedy' if greedy else True) for t in step]
                return np.asarray(out), resident.forward(TOKENS[-1])
            finally:
                resident.close()
        results[many] = run_ranks(job, rank_main)
    for many in (False, True):
        np.testing.assert_array_equal(np.asarray(results[many][1][0]), np.asarray(results[many][0][0]))
    (want, want_after), (got, got_after) = results[False][0], results[True][0]
    if greedy:
        np.testing.assert_array_equal(got, want)
    else:
        np.testing.assert_array_equal(got.view(np.uint32), np.asarray(want, np.float32).view(np.uint32))
    np.testing.assert_array_equal(got_after.view(np.uint32), want_after.view(np.uint32))


def test_bf16_lm_head_rows_read_once_give_forwards_bits():
    # A BF16 lm_head (as GLM-5.3 stores it) with matvec_kernels='x4': forward_many's head is bf16_matvec4_rows, the
    # weight read once for every row, each row bf16_matvec4's bits, so forward()'s logits bit for bit.
    from glm_vx.backend import NumpyBackend
    from glm_vx.model import GlmMoeDsaModel
    from glm_vx.quant import BF16Weights
    from validation.write_checkpoint import to_bf16_bits
    base = build(seed=3)
    rest = {n: w for n, w in base.weights.items() if n != 'lm_head.weight'}
    model = GlmMoeDsaModel(base.config, BF16Weights(rest, {'lm_head': to_bf16_bits(base.weights['lm_head.weight'])}),
                           NumpyBackend())
    results = run(model, TOKENS[6:9], matvec_kernels='x4')
    assert_same(results)
    assert results[1][3].get('bf16_matvec4_rows', 0) > 0


@pytest.mark.parametrize('graph', [False, True])
@pytest.mark.parametrize('fold', [False, True])
def test_grouped_experts_over_the_tokens_stay_near_forward(graph, fold):
    # many_moe='grouped' (#63, item 8, step 3): a verify step's routed experts grouped by expert over its tokens, as
    # prefill_moe='grouped' runs them (the router over the rows, e4m3 inputs, one grouped GEMM each for gate, up and
    # down), so each distinct expert is read once. Close to forward() a token at a time, not equal: e4m3 activations
    # in every routed expert (test_resident_prefill pins the grouped layer against NumPy). One token stays forward()'s.
    from gpu.test_resident import fp8_bf16_router_model
    model = fp8_bf16_router_model(37, hidden_size=128, moe_intermediate_size=128)
    options = dict(device_experts=True, fuse_router=True, fold_shared=fold, fp8_kernels='cvt' if fold else 'hand')
    if graph:
        options.update(graph=True, fused_attention=True)
    (logits, after, _, _), (many_logits, many_after, _, launches) = run(model, TOKENS[6:10], many_moe='grouped',
                                                                         **options)
    scale = float(np.abs(logits).max())
    np.testing.assert_allclose(many_logits, logits, atol=0.15 * scale)
    np.testing.assert_allclose(many_after, after, atol=0.15 * scale)
    assert launches['grouped_moe'] > 0 and launches.get('router_logits_rows', 0) == launches['grouped_moe']


def test_one_token_keeps_its_experts_with_grouped_on():
    # many_moe='grouped' leaves a one-token forward_many on forward()'s expert kernels: the same bits as 'rows'.
    from gpu.test_resident import fp8_bf16_router_model
    model = fp8_bf16_router_model(37, hidden_size=128, moe_intermediate_size=128)
    got = {}
    for many_moe in ('rows', 'grouped'):
        resident = ResidentGLM(model, ctx=Context(), max_tokens=32, device_experts=True, fuse_router=True,
                               fold_shared=True, fp8_kernels='cvt', many_moe=many_moe)
        try:
            for t in PREFIX:
                resident.forward(t, logits=False)
            got[many_moe] = (resident.forward_many(TOKENS[6:7])[0], dict(resident.launches))
        finally:
            resident.close()
    np.testing.assert_array_equal(got['grouped'][0].view(np.uint32), got['rows'][0].view(np.uint32))
    assert 'grouped_moe' not in got['grouped'][1]


def test_grouped_experts_need_device_experts():
    with pytest.raises(ValueError, match='many_moe'):
        ResidentGLM(build(seed=3), ctx=Context(), max_tokens=32, many_moe='grouped')
    with pytest.raises(ValueError, match='many_moe'):
        ResidentGLM(build(seed=3), ctx=Context(), max_tokens=32, many_moe='tokens')
