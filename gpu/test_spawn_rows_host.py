"""The prefill rows kernels (#63, item 5b) on the CPU through Vx's own runtime (gpu/spawn/host.py), against NumPy
and against the decode kernels they repeat a row at a time: fp8_quant_rows (fp8_quant_groups' codes and scales),
router_logits_rows + router_topk_rows (router_bf16's bits a token), moe_combine_rows, bf16_rows (the rows for cuBLASLt's
bfloat16 matmul).

Skipped unless gpu/spawn/build.sh made the libraries (VX_DISPATCH_LIB set)."""
import numpy as np
import pytest

from gpu import fp8_quant
from gpu.test_spawn_vx_host import F, bits_equal, fp8_matvec4_case, run  # noqa: F401  (run: the module's fixture)


@pytest.mark.parametrize('rows,cols,gather', [(5, 384, False), (7, 6144, True), (1, 128, True), (40, 4224, False)])
def test_fp8_quant_rows_is_quant_groups_row_major(run, rows, cols, gather):
    rng = np.random.default_rng(rows * cols)
    source = rows + 3 if gather else rows
    x = (rng.normal(size=(source, cols)) * rng.choice([1e-3, 1.0, 300.0], size=(source, 1))).astype(F)
    x[0, :128] = 0.0  # an all-zero group: the 1e-10 floor
    x[-1, 5] = np.nan
    x[-1, 7] = -1e6  # past 448 times the scale's other values: clamped
    src = rng.permutation(source)[:rows].astype(np.int32) if gather else np.zeros(1, np.int32)
    got = run('fp8_quant_rows', codes=np.zeros((rows, cols), np.uint8), scales=np.zeros((rows, cols // 128), F), x=x,
              src=src, rows=rows, cols=cols, gather=int(gather))
    picked = x[src] if gather else x
    # The hand kernel's max skips a NaN (vxk_quant_max), NumPy's would give the group a NaN scale: the NaN alone
    # gets the NaN code.
    codes, scales = fp8_quant.quant_groups(np.where(np.isnan(picked), F(0), picked))  # scales [cols / 128, rows]
    codes[np.isnan(picked)] = 127
    np.testing.assert_array_equal(got['codes'], codes)
    bits_equal(got['scales'], scales.T)


def test_bf16_rows_round_each_value_to_nearest_even(run):
    rng = np.random.default_rng(11)
    count, cols, rows = 5, 6144, 8  # rows past count keep their old bits (cuBLASLt's padding, not read back)
    x = (rng.normal(size=(rows, cols)) * rng.choice([1e-30, 1e-3, 1.0, 1e37], size=(rows, 1))).astype(F)
    x[0, :4] = [0.0, -0.0, np.inf, -np.inf]
    x[1, :3] = (np.array([0x3F808000, 0x3F818000, 0x3F80FFFF], np.uint32)).view(F)  # ties to even, and below a tie
    got = run('bf16_rows', out=np.full((rows, cols), 0xABCD, np.uint16), x=x, count=count, cols=cols)['out']
    np.testing.assert_array_equal(got[:count], bf16_bits(x[:count]))
    assert got[1, 0] == 0x3F80 and got[1, 1] == 0x3F82 and got[1, 2] == 0x3F81
    assert (got[count:] == 0xABCD).all()


def test_moe_combine_rows_sums_in_the_given_order(run):
    rng = np.random.default_rng(7)
    tokens, cols, kk, rows = 6, 300, 9, 60
    y = rng.normal(size=(rows, cols)).astype(F)
    slots = rng.integers(0, rows, size=(tokens, kk)).astype(np.int32)
    weights = rng.random(size=(tokens, kk)).astype(F)
    got = run('moe_combine_rows', out=np.zeros((tokens, cols), F), y=y, slots=slots, weights=weights, tokens=tokens,
              cols=cols, kk=kk)
    want = np.zeros((tokens, cols), F)
    for j in range(kk):
        want = (want + weights[:, j:j + 1] * y[slots[:, j]]).astype(F)
    bits_equal(got['out'], want)


@pytest.mark.parametrize('experts,cols,k,tokens', [(256, 6144, 8, 3), (33, 520, 8, 4), (7, 136, 3, 2)])
def test_router_rows_are_router_bf16_a_token(run, experts, cols, k, tokens):
    rng = np.random.default_rng(experts + cols)
    w = (rng.normal(size=(experts, cols)).astype(F).view(np.uint32) >> 16).astype(np.uint16)
    x = rng.normal(size=(tokens, cols)).astype(F)
    x[-1] = x[0]  # two tokens with one row: the same choice
    bias = (rng.normal(size=experts) * 0.1).astype(F)
    gate = w.view(np.uint32).reshape(-1)
    logits = run('router_logits_rows', logits=np.zeros((tokens, experts), F), gate=gate, x=x, tokens=tokens,
                 experts=experts, cols=cols)['logits']
    stride = k + 1
    got = run('router_topk_rows', indices=np.full((tokens, stride), -7, np.int32), weights=np.full((tokens, stride), 3.0, F),
              logits=logits, bias=bias, tokens=tokens, experts=experts, k=k, scale=2.5)
    for t in range(tokens):
        one = run('router_bf16', indices=np.full(stride, -7, np.int32), weights=np.full(stride, 3.0, F),
                  logits=np.zeros(experts, F), gate=gate, x=x[t], bias=bias, experts=experts, cols=cols, k=k, scale=2.5,
                  arrivals=np.zeros(1, np.uint32))
        bits_equal(logits[t], one['logits'])
        np.testing.assert_array_equal(got['indices'][t], one['indices'])
        bits_equal(got['weights'][t], one['weights'])
    assert (got['indices'][:, k] == -7).all() and (got['weights'][:, k] == 3.0).all()


def bf16_bits(x):
    """float32 to bfloat16 bits, nearest even (Vx's `as bf16`)."""
    b = np.asarray(x, F).view(np.uint32).astype(np.uint64)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def test_kv_rows_prefill_bf16_is_kv_rows_bf16_at_a_row(run):
    # The chunk's cache rows: each row's RMSNorm (rmsnorm_rows' sums with `threads` lanes) and rope, as bf16, at
    # start + t; against decode's kv_rows_bf16_at on the same row (its latent normalized by rmsnorm_rows), bit for bit.
    rng = np.random.default_rng(11)
    rows, rank, rot, start, cap, threads = 5, 512, 64, 3, 12, 256
    compressed = rng.normal(size=(rows, rank + rot)).astype(F)
    weight = rng.normal(size=rank).astype(F)
    angles = rng.normal(size=(rows, rot // 2)).astype(F)
    steps = np.zeros((rows, 128), F)
    steps[:, :rot // 2], steps[:, rot // 2:rot] = np.cos(angles), np.sin(angles)
    got = run('kv_rows_prefill_bf16', latents=np.zeros((cap, rank), np.uint16), rope_keys=np.zeros((cap, rot), np.uint16),
              compressed=compressed, weight=weight, steps=steps, start=start, rows=rows, rank=rank, rot=rot, eps=1e-6,
              threads=threads)
    for t in range(rows):
        normed = run('rmsnorm_rows', out=np.zeros((1, rank), F), x=compressed[t, :rank].copy(), weight=weight, rows=1,
                     dim=rank, eps=1e-6, threads=threads)['out'][0]
        one = run('kv_rows_bf16_at', latents=np.zeros((cap, rank), np.uint16), rope_keys=np.zeros((cap, rot), np.uint16),
                  latent_row=normed, rope_x=compressed[t, rank:].copy(), cosine=steps[t, :rot // 2].copy(),
                  sine=steps[t, rot // 2:rot].copy(), step=np.array([start + t, 0, 0, 0], np.int32), rank=rank, rot=rot)
        np.testing.assert_array_equal(got['latents'][start + t], one['latents'][start + t])
        np.testing.assert_array_equal(got['rope_keys'][start + t], one['rope_keys'][start + t])
    assert not got['latents'][:start].any() and not got['latents'][start + rows:].any()
    out = run('rows_bf16_f32', out=np.zeros((cap, rank), F), x=got['latents'], rows=cap, cols=rank)['out']
    np.testing.assert_array_equal(bf16_bits(out), got['latents'])


def test_q_rows_and_mha_prefill_are_causal_attention(run):
    # q_rows_prefill: each (token, head)'s nope values, then its rope values rotated as the rope cache's (packed
    # [even, odd]); mha_prefill: query i at start + i over keys 0..start + i, against float64 NumPy.
    rng = np.random.default_rng(13)
    heads, nope, rot, value, start, queries = 3, 24, 8, 16, 5, 4
    keys = start + queries
    query = rng.normal(size=(queries, heads * (nope + rot))).astype(F)
    angles = rng.normal(size=(queries, rot // 2)).astype(F)
    steps = np.zeros((queries, 64), F)
    steps[:, :rot // 2], steps[:, rot // 2:rot] = np.cos(angles), np.sin(angles)
    q = run('q_rows_prefill', q_out=np.zeros((queries, heads, nope + rot), F), query=query, steps=steps, rows=queries,
            heads=heads, nope=nope, rot=rot)['q_out']
    raw = query.reshape(queries, heads, nope + rot)
    even, odd = raw[:, :, nope::2], raw[:, :, nope + 1::2]
    c, s = steps[:, None, :rot // 2], steps[:, None, rot // 2:rot]
    want_q = np.concatenate([raw[:, :, :nope], even * c - odd * s, odd * c + even * s], -1)
    np.testing.assert_allclose(q, want_q, rtol=1e-6, atol=1e-6)
    kv = rng.normal(size=(keys, heads, nope + value)).astype(F)
    k_rope = rng.normal(size=(keys, rot)).astype(F)
    scale = F((nope + rot) ** -0.5)
    o = run('mha_prefill', o=np.zeros((queries, heads, value), F), q=q, kv=kv, k_rope=k_rope, start=start, queries=queries,
            heads=heads, nope=nope, rot=rot, value=value, scale=scale)['o']
    want = np.zeros((queries, heads, value))
    for i in range(queries):
        n = start + i + 1
        for h in range(heads):
            score = (kv[:n, h, :nope].astype(np.float64) @ q[i, h, :nope] + k_rope[:n] @ q[i, h, nope:]) * scale
            p = np.exp(score - score.max())
            want[i, h] = p @ kv[:n, h, nope:] / p.sum()
    np.testing.assert_allclose(o, want, rtol=2e-5, atol=2e-6)


def test_index_scores_and_topk_rows_are_each_querys_stable_top_k(run):
    # index_scores_rows: query i's scores over keys 0..start + i (sum_h w * relu(q.k * scale)); topk_select_rows: the
    # stable top-k set of each row in position order, nothing for a row with tokens <= k. Ties: repeated keys.
    rng = np.random.default_rng(17)
    heads, dim, start, queries, k = 4, 16, 9, 6, 5
    keys = rng.normal(size=(start + queries, dim)).astype(F)
    keys[3] = keys[7]  # equal scores: the lower position first
    q = rng.normal(size=(queries, heads, dim)).astype(F)
    w = rng.random(size=(queries, heads)).astype(F)
    scale = F(dim ** -0.5)
    cols = 32
    scores = run('index_scores_rows', scores=np.full((queries, cols), -7.0, F), q=q, keys=keys, weights=w, start=start,
                 queries=queries, heads=heads, dim=dim, scale=scale)['scores']
    for i in range(queries):
        n = start + i + 1
        want = (np.maximum((q[i].astype(np.float64) @ keys[:n].T) * scale, 0) * w[i][:, None]).sum(0)
        np.testing.assert_allclose(scores[i, :n], want, rtol=2e-5, atol=1e-6)
        assert (scores[i, n:] == -7.0).all()
    ids = run('topk_select_rows', out_ids=np.full((queries, k), -1, np.int32), scores=scores.view(np.int32), start=start,
              rows=queries, k=k)['out_ids']
    for i in range(queries):
        n = start + i + 1
        np.testing.assert_array_equal(ids[i], np.sort(np.argsort(-scores[i, :n], kind='stable')[:k]))


@pytest.mark.parametrize('per', [1, 3])
def test_slot_ids_move_each_rows_ids_to_its_slot(run, per):
    # slot_ids (#82, M0): row t's key ids, positions in slot t // per's sequence, become rows of the slots' shared
    # cache (+ (t // per) * slot_rows) for the first `count` rows; -1 stays -1 and rows past count keep their ids.
    rng = np.random.default_rng(23)
    rows, count, k, slot_rows = 8, 7, 300, 1024
    ids = rng.integers(0, slot_rows, size=(rows, k)).astype(np.int32)
    ids[1, :7] = -1
    ids[5, 100:] = -1
    got = run('slot_ids', ids=ids.copy(), count=count, k=k, slot_rows=slot_rows, per=per)['ids']
    want = ids.copy()
    for t in range(count):
        want[t] = np.where(ids[t] >= 0, ids[t] + (t // per) * slot_rows, -1)
    np.testing.assert_array_equal(got, want)


def test_mha_prefill_sparse_attends_to_each_querys_selection(run):
    rng = np.random.default_rng(19)
    heads, nope, rot, value, start, queries, topk = 2, 8, 4, 8, 3, 5, 4
    keys = start + queries
    q = rng.normal(size=(queries, heads, nope + rot)).astype(F)
    kv = rng.normal(size=(keys, heads, nope + value)).astype(F)
    k_rope = rng.normal(size=(keys, rot)).astype(F)
    selected = np.zeros((queries, topk), np.int32)
    for i in range(queries):
        if start + i + 1 > topk:
            selected[i] = np.sort(rng.choice(start + i + 1, topk, replace=False))
    scale = F((nope + rot) ** -0.5)
    o = run('mha_prefill_sparse', o=np.zeros((queries, heads, value), F), q=q, kv=kv, k_rope=k_rope, selected=selected,
            start=start, queries=queries, heads=heads, nope=nope, rot=rot, value=value, topk=topk, scale=scale)['o']
    for i in range(queries):
        n = start + i + 1
        pick = np.arange(n) if n <= topk else selected[i]
        for h in range(heads):
            score = (kv[pick, h, :nope].astype(np.float64) @ q[i, h, :nope] + k_rope[pick] @ q[i, h, nope:]) * scale
            p = np.exp(score - score.max())
            np.testing.assert_allclose(o[i, h], p @ kv[pick, h, nope:] / p.sum(), rtol=2e-5, atol=2e-6)


def mha_float64(q, kv, k_rope, start, queries, nope=192):
    """Causal attention in float64 over bf16-rounded q, keys and values: query i at start + i sees keys
    0..start + i. o [queries, heads, value]."""
    rounded = lambda x: (bf16_bits(x).astype(np.uint32) << 16).view(F).astype(np.float64)
    q, kv, k_rope = rounded(q), rounded(kv), rounded(k_rope)
    heads, keys, scale = q.shape[1], start + queries, q.shape[2] ** -0.5
    seen = np.arange(keys)[None, :] <= start + np.arange(queries)[:, None]
    o = np.zeros((queries, heads, kv.shape[2] - nope))
    for h in range(heads):
        score = (q[:, h, :nope] @ kv[:keys, h, :nope].T + q[:, h, nope:] @ k_rope[:keys].T) * scale
        p = np.exp(np.where(seen, score, -np.inf) - np.where(seen, score, -np.inf).max(1, keepdims=True))
        o[:, h] = p @ kv[:keys, h, nope:] / p.sum(1, keepdims=True)
    return o


def mha_tc_inputs(heads, start, queries, seed, rising=False):
    """q [queries, heads, 256], kv [keys, heads, 448] and k_rope [keys, 64] of normal values. With rising, every
    query's rope part is one vector r and key j's is 3 r j / keys, so later keys score higher and a query's max
    rises with each tile of keys."""
    rng = np.random.default_rng(seed)
    keys = start + queries
    q = rng.normal(size=(queries, heads, 256)).astype(F)
    kv = rng.normal(size=(keys, heads, 448)).astype(F)
    k_rope = rng.normal(size=(keys, 64)).astype(F)
    if rising:
        r = rng.normal(size=64).astype(F)
        q[:, :, 192:] = r
        k_rope = (3 * r[None, :] * (np.arange(keys, dtype=F) / keys)[:, None]).astype(F)
    return q, kv, k_rope


def run_mha_tc(run, q, kv, k_rope, start, queries, rows=None, nope=192, fill=0.0):
    heads = q.shape[1]
    o = np.full((rows or queries, heads * 256), fill, F)
    return run('mha_prefill_tc', o=o, q=q, kv=kv, k_rope=k_rope, start=start, queries=queries, heads=heads, nope=nope,
               rot=64, value=256, scale=F(256 ** -0.5))['o']


# mha_prefill_tc: mha_prefill's attention for GLM-5.3's shapes (nope 192, rope 64, value 256) on the tensor cores,
# 64 queries and 64 keys a tile. Its products are of bf16 values with f32 sums, and P is rounded to bf16 for P V, so
# it agrees with float64 attention over bf16-rounded inputs to bf16 rounding, not bit for bit.
@pytest.mark.parametrize('heads,start,queries,rising', [
    (2, 0, 70, False),  # query 0 sees one key; two query tiles, the second partly past queries
    (1, 100, 5, False),  # one query tile over two key tiles, the second partly past the queries
    (3, 37, 130, False),  # three query tiles over three key tiles, none of them on a multiple of 64
    (1, 0, 1, False),
    (2, 200, 40, True),  # the max of each query rises with each of its four key tiles
])
def test_mha_prefill_tc_is_causal_attention_to_bf16_rounding(run, heads, start, queries, rising):
    q, kv, k_rope = mha_tc_inputs(heads, start, queries, seed=heads * 1000 + start + queries, rising=rising)
    got = run_mha_tc(run, q, kv, k_rope, start, queries).reshape(queries, heads, 256)
    want = mha_float64(q, kv, k_rope, start, queries)
    np.testing.assert_allclose(got, want, rtol=0, atol=5e-3 * max(1.0, float(np.abs(want).max())))


def test_mha_prefill_tc_writes_its_tiles_rows_only_and_nothing_off_its_shape(run):
    # o with more rows than queries: the last tile (rows 64..127) writes all its rows, the rows after it keep their
    # values. With nope 128 the kernel writes nothing.
    heads, start, queries = 1, 5, 70
    q, kv, k_rope = mha_tc_inputs(heads, start, queries, seed=23)
    got = run_mha_tc(run, q, kv, k_rope, start, queries, rows=140, fill=7.0)
    want = mha_float64(q, kv, k_rope, start, queries).reshape(queries, 256)
    np.testing.assert_allclose(got[:queries], want, rtol=0, atol=5e-3 * max(1.0, float(np.abs(want).max())))
    assert np.isfinite(got[queries:128]).all() and (got[128:] == 7.0).all()
    assert (run_mha_tc(run, q, kv, k_rope, start, queries, nope=128, fill=7.0) == 7.0).all()


@pytest.mark.parametrize('tokens,kk,experts', [(5, 3, 7), (40, 9, 257), (300, 9, 257)])
def test_moe_group_kernels_are_a_stable_sort_by_expert(run, tokens, kk, experts):
    # moe_group_count / _offsets / _place (Vx's std::nn counting sort) and moe_group_finish: the pairs grouped by
    # expert in pair order, the starts, each pair's grouped row, and each token's grouped rows ranked by expert id (with
    # its router slot).
    rng = np.random.default_rng(tokens)
    ids = np.stack([rng.choice(experts - 1, kk - 1, replace=False) for _ in range(tokens)]).astype(np.int32)
    ids = np.concatenate([ids, np.full((tokens, 1), experts - 1, np.int32)], 1)  # the shared expert last
    rows = tokens * kk
    blocks = -(-rows // 256)
    flat = ids.reshape(-1).copy()
    counts = run('moe_group_count', counts=np.zeros((blocks, experts), np.int32), ids=flat, n=rows, experts=experts)['counts']
    got = run('moe_group_offsets', base=np.zeros((blocks, experts), np.int32), starts=np.zeros(experts + 1, np.int32),
              tile_expert=np.zeros(rows, np.int32), order=np.zeros(rows, np.int32), counts=counts, n=rows, experts=experts,
              align=1)
    placed = run('moe_group_place', order=got['order'], row_of=np.full(rows, -1, np.int32), ids=flat, base=got['base'],
                 n=rows)
    want = np.argsort(flat, kind='stable')
    np.testing.assert_array_equal(placed['order'], want)
    np.testing.assert_array_equal(got['starts'], np.searchsorted(flat[want], np.arange(experts + 1)))
    slot_of = np.empty(rows, np.int64)
    slot_of[want] = np.arange(rows)
    np.testing.assert_array_equal(placed['row_of'], slot_of)
    fin = run('moe_group_finish', slots=np.full((tokens, kk), -1, np.int32), picks=np.full((tokens, kk), -1, np.int32),
              row_of=placed['row_of'], ids=flat, tokens=tokens, kk=kk)
    by_id = np.argsort(ids, axis=1, kind='stable')
    np.testing.assert_array_equal(fin['picks'].reshape(tokens, kk), by_id)
    np.testing.assert_array_equal(fin['slots'].reshape(tokens, kk), slot_of.reshape(tokens, kk)[np.arange(tokens)[:, None], by_id])


@pytest.mark.parametrize('m', [1, 2, 3, 4])  # each m its own loop
def test_bf16_matvec4_rows_is_bf16_matvec4_a_vector(run, m):
    rng = np.random.default_rng(m)
    rows, cols = 37, 264
    w = (rng.normal(size=(rows, cols)).astype(F).view(np.uint32) >> 16).astype(np.uint16)
    x = rng.normal(size=(4, cols)).astype(F)
    gate = w.view(np.uint32).reshape(-1)
    got = run('bf16_matvec4_rows', out=np.full((4, rows), -9.0, F), weight=gate, x=x.reshape(-1), rows=rows, cols=cols, m=m)['out']
    for v in range(m):
        one = run('bf16_matvec4', out=np.zeros(rows, F), weight=gate, x=x[v].copy(), rows=rows, cols=cols)['out']
        bits_equal(got[v], one)
    assert (got[m:] == -9.0).all()


# fp8_matvec_cvt_tiles_m4 (#16, the verify step's projections, many_linear='rows'): each weight word decoded once for up
# to four vectors, and out[t] the decode kernel's on x[t], bit for bit (the `_ref` builds). (264, 1008) crosses a
# 128-row scale block and ends in a partial tile; 270 rows end in a partial block (and an odd last row); NaN codes make
# a row NaN in both. Rows of out past m are not written.
@pytest.mark.parametrize('rows,cols,m', [(8, 144, 1), (264, 1008, 3), (136, 6144, 4), (270, 576, 2), (16, 528, 4)])
def test_fp8_matvec_cvt_tiles_m4_is_cvt_tiles_a_vector(run, rows, cols, m):
    weight, scales, _, _ = fp8_matvec4_case(rows, cols, rows + cols + m, nan_rows=[r for r in (1, 129) if r < rows])
    x = np.random.default_rng(m).normal(size=(m, cols)).astype(F)
    words, flat = weight.view(np.uint32).reshape(-1), scales.reshape(-1)
    got = run('fp8_matvec_cvt_tiles_m4_ref', out=np.full((m + 1, rows), 7.0, F), weight=words, scales=flat,
              x=x.reshape(-1), rows=rows, cols=cols, m=m)['out']
    for t in range(m):
        want = run('fp8_matvec_cvt_tiles_ref', out=np.zeros(rows, F), weight=words, scales=flat, x=x[t].copy(),
                   rows=rows, cols=cols)['out']
        bits_equal(got[t], want)
    assert (got[m] == 7.0).all()


def test_fp8_matvec_cvt_tiles_m4_shapes(run):
    # cols % 16 != 0 writes zeros, as fp8_matvec_cvt_tiles does; m outside 1..4 writes nothing.
    got = run('fp8_matvec_cvt_tiles_m4_ref', out=np.full((3, 8), 7.0, F), weight=np.ones(8 * 40 // 4, np.uint32),
              scales=np.ones(1, F), x=np.ones(2 * 40, F), rows=8, cols=40, m=2)['out']
    assert (got[:2] == 0.0).all() and (got[2] == 7.0).all()
    for m in (0, 5):
        got = run('fp8_matvec_cvt_tiles_m4_ref', out=np.full((5, 8), 7.0, F), weight=np.ones(8 * 144 // 4, np.uint32),
                  scales=np.ones(2, F), x=np.ones(5 * 144, F), rows=8, cols=144, m=m)['out']
        assert (got == 7.0).all()


# fp8_matvec_cvt_tiles3_m4 (#16, the verify step's q_a, kv_a and wk in one launch): out_a[t], out_b[t] and out_c[t] are
# the decode kernel's on x[t] with matrix A, B and C, bit for bit (the `_ref` builds). (264, 72, 16) are GLM-5.3's
# q_a/kv_a/wk row counts over 8 (a 128-row scale block crossed, a partial tile at 1008); 9 and 5 rows end in partial
# blocks. rows_c = 0 writes nothing to out_c, and rows past m are not written.
@pytest.mark.parametrize('rows_a,rows_b,rows_c,cols,m', [(20, 9, 5, 640, 3), (16, 13, 0, 144, 4),
                                                         (264, 72, 16, 1008, 2), (136, 24, 8, 6144, 4), (8, 8, 8, 528, 1)])
def test_fp8_matvec_cvt_tiles3_m4_is_cvt_tiles_per_matrix_and_vector(run, rows_a, rows_b, rows_c, cols, m):
    mats = [fp8_matvec4_case(r, cols, r * 3 + cols + m, nan_rows=[1] if r > 1 else [])[:2]
            for r in (rows_a, rows_b, max(rows_c, 1))]
    x = np.random.default_rng(m + cols).normal(size=(m, cols)).astype(F)
    words = lambda w: w.view(np.uint32).reshape(-1)
    outs = {f'out_{k}': np.full((m + 1, max(r, 1)), 7.0, F) for k, r in zip('abc', (rows_a, rows_b, rows_c))}
    got = run('fp8_matvec_cvt_tiles3_m4_ref', **outs, x=x.reshape(-1), cols=cols, m=m,
              weight_a=words(mats[0][0]), scales_a=mats[0][1].reshape(-1), rows_a=rows_a,
              weight_b=words(mats[1][0]), scales_b=mats[1][1].reshape(-1), rows_b=rows_b,
              weight_c=words(mats[2][0]), scales_c=mats[2][1].reshape(-1), rows_c=rows_c)
    for k, (w, sc), rows in zip('abc', mats, (rows_a, rows_b, rows_c)):
        out = got[f'out_{k}']
        for t in range(m):
            want = run('fp8_matvec_cvt_tiles_ref', out=np.zeros(rows, F), weight=words(w), scales=sc.reshape(-1),
                       x=x[t].copy(), rows=rows, cols=cols)['out'] if rows else np.zeros(0, F)
            bits_equal(out[t, :rows], want)
        assert (out[m] == 7.0).all() and (out[:, rows:] == 7.0).all(), k


# fp8_moe_cvt_gate_up_rows (#63, item 8: the MTP verify step's dense MLPs over its tokens, one launch): token t's
# outputs are the decode kernel's on x[t], bit for bit (the `_ref` builds, which give the sm_90 builds' bits).
@pytest.mark.parametrize('inter,cols,count', [(4, 144, 1), (132, 1008, 3), (256, 6144, 4), (8, 576, 8)])
def test_fp8_moe_cvt_gate_up_rows_is_one_expert_a_token(run, inter, cols, count):
    gate, gate_scales, _, _ = fp8_matvec4_case(inter, cols, inter + cols)
    up, up_scales, _, _ = fp8_matvec4_case(inter, cols, inter + cols + 1)
    x = np.random.default_rng(count + 1).normal(size=(count, cols)).astype(F)
    weights = dict(gate=gate.view(np.uint32).reshape(-1), gate_scales=gate_scales.reshape(-1),
                   up=up.view(np.uint32).reshape(-1), up_scales=up_scales.reshape(-1))
    got = run('fp8_moe_cvt_gate_up_rows_ref', act=np.full((count + 1) * inter, 7.0, F), x=x.reshape(-1), inter=inter,
              cols=cols, count=count, **weights)['act']
    for t in range(count):
        # forward()'s _fma_gate_up: expert 0 of one, up_row 0, stride inter
        want = run('fp8_moe_cvt_gate_up_ref', act=np.zeros(inter, F), x=x[t].copy(), ids=np.zeros(1, np.int32), k=1,
                   experts=1, inter=inter, up_row=0, stride=inter, cols=cols, **weights)['act']
        bits_equal(got[t * inter:(t + 1) * inter], want)
    assert (got[count * inter:] == 7.0).all()


def test_concat_rows_puts_two_matrices_side_by_side(run):
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(6, 40)).astype(F), rng.normal(size=(6, 40)).astype(F)
    got = run('concat_rows', out=np.full((6, 90), -7.0, F), a=a, b=b, rows=5, n=40)['out']
    bits_equal(got[:5, :80], np.concatenate([a[:5], b[:5]], axis=1))
    assert (got[5] == -7.0).all() and (got[:, 80:] == -7.0).all()


@pytest.mark.parametrize('wide', [0, 1])
def test_rows_inputs_are_decode_inputs_a_row(run, wide):
    # rows_inputs (#63, item 8): each row's embedding (the given token for row 0, then tokens[first + r]; bf16 bits
    # shifted or float32 bits) and its position's table row, bit for bit; with count_row the step buffer's last two
    # (count, splits) from that row; a token or a position out of range reads row 0; rows past count left alone.
    rng = np.random.default_rng(12 + wide)
    hidden, width, vocab, positions = 300, 68, 5, 9
    bits16 = rng.integers(0, 2 ** 16, size=vocab * hidden).astype(np.uint16)
    bits32 = rng.integers(-2 ** 31, 2 ** 31, size=vocab * hidden).astype(np.int32)
    table = rng.integers(-2 ** 31, 2 ** 31, size=positions * width).astype(np.int32)
    tokens = np.array([9, 3, -1, 4, 0, 2], np.int32)
    embedding = lambda t: (bits32[t * hidden:(t + 1) * hidden].view(np.uint32) if wide
                           else bits16[t * hidden:(t + 1) * hidden].astype(np.uint32) << 16)
    for token, first, start, count, count_row in ((2, 0, 3, 4, -1), (-1, 1, 7, 3, -1), (4, 2, 5, 1, 2),
                                                 (-1, 3, 8, 2, 1)):
        got = run('rows_inputs', emb=np.full((4, hidden), -7.0, F), steps=np.full((4, width + 4), -7.0, F),
                  embed16=bits16, embed32=bits32, table=table, tokens=tokens, token=token, first=first, start=start,
                  count=count, count_row=count_row, hidden=hidden, width=width, vocab=vocab, positions=positions,
                  wide=wide)
        emb, steps = (np.asarray(got[k], F) for k in ('emb', 'steps'))
        for r in range(count):
            t = token if r == 0 and token >= 0 else int(tokens[first + r])
            np.testing.assert_array_equal(emb[r].view(np.uint32), embedding(t if 0 <= t < vocab else 0))
            p = start + r if start + r < positions else 0
            row = table[p * width:(p + 1) * width].copy()
            if count_row >= 0:
                row[-2:] = table[(count_row + 1) * width - 2:(count_row + 1) * width]
            np.testing.assert_array_equal(steps[r, :width].view(np.int32), row)
            assert (steps[r, width:] == -7.0).all()
        assert (emb[count:] == -7.0).all() and (steps[count:] == -7.0).all()


def test_token_next_is_decode_nexts_choice_in_a_slot(run):
    # token_next (#63, item 8): decode_next's token (the first largest of the ranks' values, -1 for a NaN or an
    # infinite largest value) in tokens[slot], the other slots left alone.
    def pick(values, ids, slot=2):
        pairs = np.stack([np.array(values, F).view(np.int32), np.array(ids, np.int32)], 1).ravel()
        got = run('token_next', tokens=np.full(4, 55, np.int32), pairs=pairs, ranks=len(values), slot=slot)['tokens']
        assert [int(v) for i, v in enumerate(got) if i != slot] == [55] * 3
        return int(got[slot])
    assert pick([1.5, 2.5, 2.5, -1.0], [0, 7, 9, 3]) == 7
    assert pick([-np.inf, 0.5], [4, 6], slot=0) == 6
    assert pick([0.5], [11], slot=3) == 11
    for values in ([1.0, np.nan], [np.nan, 1.0], [np.inf, 1.0], [-np.inf, -np.inf]):
        assert pick(values, [1, 2]) == -1, values


# topk_select_bitmap_rows_at (#16, the MTP verify step's indexer under many_attention='rows'): block blk is
# topk_select_bitmap_at on the launch's token blk, with that token's scores, bins and step (its tokens in
# at[blk][step_at + 1]); the caller's views start at the launch's first token. Each row's selection is that kernel's:
# the stable top-k set in position order, nothing for tokens <= k, and the row's bins left zero.
@pytest.mark.parametrize('row0,rows', [(0, 1), (1, 3), (0, 8), (5, 2)])
def test_topk_select_bitmap_rows_at_is_topk_select_bitmap_at_a_row(run, row0, rows):
    from gpu.test_spawn_vx_host import bitmap_scores, score_bins, stable_set
    k, width, step_at, block = 2048, 2048, 6, 12
    # bin2048's threshold bin holds 2048 keys (listed), bin2049's one more (the scores read again); 2048 tokens is k.
    cases = [(3001, 'normal'), (6000, 'bin2048'), (2048, 'ints'), (6000, 'bin2049'), (5000, 'tail'), (2049, 'ints'),
             (4096, 'nan'), (7000, 'recent')][row0:row0 + rows]
    stride = 7040  # 7000 rounded up to 128 (index_scores_mma_hist_rows_at's row stride)
    scores = np.full((rows, stride), np.inf, F)  # past a row's tokens: never selected
    hist = np.zeros((rows, 4096), np.uint32)
    at = np.full((rows, block), -9, np.int32)
    for r, (tokens, kind) in enumerate(cases):
        s = bitmap_scores(tokens, kind, np.random.default_rng(tokens * 7 + row0 + r))
        scores[r, :tokens] = s
        at[r, step_at:step_at + 4] = [tokens - 1, tokens, min(k, tokens), 1]
        hist[r] = score_bins(s) if tokens > k else np.arange(4096, dtype=np.uint32)
    got = run('topk_select_bitmap_rows_at', out_ids=np.full(rows * width, -7, np.int32),
              scores=scores.view(np.int32).ravel(), hist=hist, at=at, step_at=step_at, rows=rows, stride=stride,
              width=width, k=k)
    out = np.asarray(got['out_ids']).reshape(rows, width)
    for r, (tokens, _) in enumerate(cases):
        want = stable_set(scores[r, :tokens], k) if tokens > k else np.full(width, -7, np.int32)
        np.testing.assert_array_equal(out[r], want)
    np.testing.assert_array_equal(got['hist'], 0)
def test_embed_rows_are_the_hosts_rows(run):
    # prefill_embed='device': each row is the token's bfloat16 embedding as float32, the bits embeddings() writes
    # (the bf16 bits as the high half); a token outside the vocabulary reads row 0.
    rng = np.random.default_rng(71)
    vocab, hidden, rows = 37, 96, 5
    table = rng.integers(0, 1 << 16, size=vocab * hidden, dtype=np.uint16)
    table[(table & 0x7F80) == 0x7F80] = 0  # no NaN or infinity: compare as numbers too
    tokens = np.array([3, 36, 0, 40, -2], np.int32)
    got = run('embed_rows', x=np.full((rows + 2, hidden), 7, F), embed=table, tokens=tokens, rows=rows, hidden=hidden,
              vocab=vocab)['x']
    want = np.full((rows + 2, hidden), 7, F)
    for r, t in enumerate(tokens):
        t = t if 0 <= t < vocab else 0
        want[r] = (table[t * hidden:(t + 1) * hidden].astype(np.uint32) << 16).view(F)
    bits_equal(got, want)
