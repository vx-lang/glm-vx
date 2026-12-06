"""Batched decode's kernels over the rows of different sequences (#82) on the CPU through Vx's own runtime
(gpu/spawn/host.py): each sequence holds a slot of the caches (rows slot * slot_rows ..), and each kernel gives every
row what the one-sequence kernel gives that row on its own slot, bit for bit.

Skipped unless gpu/spawn/build.sh made the libraries (VX_DISPATCH_LIB set)."""
import numpy as np
import pytest

from gpu.test_spawn_verify_host import ROT, input_rows
from gpu.test_spawn_vx_host import F, bits_equal, run, to_bf16  # noqa: F401  (run: the fixture)


def slot_steps(rng, slots, positions, slot_cap, topk, splits_max, block=128):
    """Batched decode's input rows: decode's step buffer [position, tokens, count, splits] (count min(topk, tokens))
    and each row's key base, its slot's first cache row."""
    tokens = [p + 1 for p in positions]
    counts = [min(topk, t) for t in tokens]
    splits = [min(splits_max, max(1, (c + 31) // 32)) for c in counts]
    steps, at = input_rows(rng, positions, block=block, counts=counts, splits=splits)
    at[:, ROT + 4] = [s * slot_cap for s in slots]
    return steps, at


def slot_rows(slots, positions, slot_cap):
    """Each row's cache row: its slot's first row plus its position."""
    return np.array([s * slot_cap + p for s, p in zip(slots, positions)], np.int32)


def test_kv_cache_slots_at_is_kv_cache_rows_at_on_each_rows_slot(run):
    # Five sequences' tokens in one launch, each at its own slot and position; a sixth row with a negative
    # cache row (bucket padding) and a seventh past the caches' rows write nothing.
    rng = np.random.default_rng(31)
    rank, slot_cap, n_slots, threads = 512, 16, 6, 256
    slots, positions = [3, 0, 5, 1, 2, 4, 5], [7, 0, 15, 9, 3, 2, 4]
    rows = len(slots)
    compressed = rng.normal(size=(rows, rank + ROT)).astype(F)
    weight = rng.normal(size=rank).astype(F)
    steps, at = input_rows(rng, positions)
    dest = slot_rows(slots, positions, slot_cap)
    dest[5] = -1 - 5
    cap = n_slots * slot_cap
    dest[6] = cap + 4
    caches = dict(latents=np.zeros((cap, rank), np.uint16), rope_keys=np.zeros((cap, ROT), np.uint16))
    got = run('kv_cache_slots_at', **caches, compressed=compressed, weight=weight, steps=steps, dest=dest, rows=rows,
              positions=cap, rank=rank, rot=ROT, eps=1e-6, threads=threads)
    want = {name: c.copy() for name, c in caches.items()}
    for t in range(5):
        s, p = slots[t], positions[t]
        one = run('kv_cache_rows_at', latents=np.zeros((slot_cap, rank), np.uint16),
                  rope_keys=np.zeros((slot_cap, ROT), np.uint16), compressed=compressed[t:t + 1].copy(), weight=weight,
                  steps=steps[t:t + 1].copy(), at=at[t:t + 1].copy(), step_at=ROT, rows=1, positions=slot_cap,
                  rank=rank, rot=ROT, eps=1e-6, threads=threads)
        for name in want:
            want[name][s * slot_cap + p] = one[name][p]
    for name in want:
        np.testing.assert_array_equal(got[name], want[name])
    written = {s * slot_cap + p for s, p in zip(slots[:5], positions[:5])}
    for r in range(cap):
        assert got['latents'][r].any() == (r in written) and got['rope_keys'][r].any() == (r in written)


def test_index_key_slots_at_is_index_key_rows_at_on_each_rows_slot(run):
    rng = np.random.default_rng(37)
    dim, slot_cap, n_slots, threads = 128, 8, 4, 256
    slots, positions = [2, 0, 3, 1, 0], [5, 7, 0, 3, 1]
    rows = len(slots)
    ik = rng.normal(size=(rows, dim)).astype(F)
    weight, bias = rng.normal(size=dim).astype(F), rng.normal(size=dim).astype(F)
    steps, at = input_rows(rng, positions)
    dest = slot_rows(slots, positions, slot_cap)
    dest[4] = -1 - 4  # padding: writes nothing
    cap = n_slots * slot_cap
    got = run('index_key_slots_at', keys=np.full((cap, dim), 7, F), ik=ik, weight=weight, bias=bias, steps=steps,
              dest=dest, rows=rows, positions=cap, dim=dim, rot=ROT, eps=1e-6, threads=threads)['keys']
    want = np.full((cap, dim), 7, F)
    for t in range(4):
        s, p = slots[t], positions[t]
        one = run('index_key_rows_at', keys=np.full((slot_cap, dim), 7, F), ik=ik[t:t + 1].copy(), weight=weight,
                  bias=bias, steps=steps[t:t + 1].copy(), at=at[t:t + 1].copy(), step_at=ROT, rows=1,
                  positions=slot_cap, dim=dim, rot=ROT, eps=1e-6, threads=threads)['keys']
        want[s * slot_cap + p] = one[p]
    bits_equal(got, want)
    assert (got[0 * slot_cap + 1] == 7).all()


@pytest.mark.parametrize('heads', [16, 32])
def test_mla_tc_slots_at_is_mla_tc_at_on_each_rows_slot(run, heads):
    # Four sequences: one within index_topk (every cached token, as decode's copy of positions into its selection),
    # one at exactly index_topk tokens, two past it with selections (one with ids out of range: skipped). Each row's
    # numerator and stats are mla_tc_at's on its own slot of the caches, and the merge gives mla_flash_merge_at's.
    rng = np.random.default_rng(heads + 43)
    rank, slot_cap, n_slots, topk, splits_max = 512, 320, 4, 256, 8
    groups = heads // 16
    nb = groups * splits_max
    slots, positions = [2, 0, 3, 1], [40, 255, 300, 290]
    rows = len(slots)
    cap = n_slots * slot_cap
    kv, kr = to_bf16(rng.normal(size=(cap, rank))), to_bf16(rng.normal(size=(cap, ROT)))
    q_t = to_bf16(rng.normal(size=(rows * groups * 1024, 8)))
    qr_t = to_bf16(rng.normal(size=(rows * groups * 128, 8)))
    selected = np.full((rows, topk), 5, np.int32)  # rows within index_topk must not read it
    selected[2] = rng.choice(301, size=topk, replace=False)
    selected[3] = rng.integers(0, 291, size=topk)
    selected[3, 7], selected[3, 100] = -1, 291  # past the row's tokens: skipped
    steps, at = slot_steps(rng, slots, positions, slot_cap, topk, splits_max)
    scale = F(72 ** -0.5)
    common = dict(heads=heads, rank=rank, rope_dim=ROT, selection_stride=0, splits_max=splits_max, scale=scale)
    got = run('mla_tc_slots_at', numerator=np.zeros((rows * nb * 16, rank), F), stats=np.zeros((rows * nb, 32), F),
              q_t=q_t, qr_t=qr_t, cache_latent=kv, cache_rope=kr, selected=selected, at=at, step_at=ROT, rows=rows,
              **common)
    merged = run('mla_flash_merge_rows_at', out=np.full((rows * heads, rank), 7, F),
                 numerator=got['numerator'].reshape(rows * groups, splits_max, 16 * rank),
                 stats=got['stats'].reshape(rows * groups, splits_max, 32), at=at, step_at=ROT, rows=rows, heads=heads,
                 rank=rank, splits_max=splits_max)['out']
    for r in range(rows):
        s, p = slots[r], positions[r]
        step = at[r, ROT:ROT + 4].copy()
        within = p + 1 <= topk
        sel = np.arange(topk, dtype=np.int32) if within else selected[r].copy()
        one = run('mla_tc_at', numerator=np.zeros((nb * 16, rank), F), stats=np.zeros((nb, 32), F),
                  q_t=q_t[r * groups * 1024:(r + 1) * groups * 1024].copy(),
                  qr_t=qr_t[r * groups * 128:(r + 1) * groups * 128].copy(),
                  cache_latent=kv[s * slot_cap:(s + 1) * slot_cap].copy(),
                  cache_rope=kr[s * slot_cap:(s + 1) * slot_cap].copy(), selected=sel, step=step, **common)
        bits_equal(got['numerator'][r * nb * 16:(r + 1) * nb * 16], one['numerator'])
        bits_equal(got['stats'][r * nb:(r + 1) * nb], one['stats'])
        out = run('mla_flash_merge_at', out=np.full((heads, rank), 7, F),
                  numerator=one['numerator'].reshape(groups, splits_max, 16 * rank),
                  stats=one['stats'].reshape(groups, splits_max, 32), step=step, heads=heads, rank=rank,
                  splits_max=splits_max)['out']
        bits_equal(merged[r * heads:(r + 1) * heads], out)
        assert np.abs(out).max() > 0


def test_argmax_pair_rows_is_argmax_pair_a_row(run):
    # lm_head's rows of a batched step: each row's (value, offset + index) pair in its 16-byte slot, as argmax_pair
    # gives on that row; ties take the first; words 2 and 3 of a slot are left alone.
    rng = np.random.default_rng(53)
    rows, dim, offset, threads = 6, 1000, 3000, 1024
    x = rng.normal(size=(rows, dim)).astype(F)
    x[2, 17] = x[2, 400] = 50.0  # a tie
    x[4] = -1.0  # all equal
    got = run('argmax_pair_rows', out=np.full((rows, 4), 7, F), x=x, rows=rows, dim=dim, offset=offset,
              threads=threads)['out']
    for r in range(rows):
        one = run('argmax_pair', out=np.full(2, 7, F), x=x[r].copy(), dim=dim, offset=offset, threads=threads)['out']
        bits_equal(got[r, :2], one)
        assert (got[r, 2:] == 7).all()
    assert got[2, 1].view(np.int32) == offset + 17 and got[4, 1].view(np.int32) == offset


def test_moe_combine_cols_bf16_is_moe_combine_rows_bf16(run):
    # A block a (token, 256 columns): every element the same sum in the same order, so the same bits; columns past a
    # multiple of 256 included.
    rng = np.random.default_rng(59)
    tokens, cols, kk, ys = 5, 600, 9, 40
    y = to_bf16(rng.normal(size=(ys, cols)))
    slots = np.stack([rng.choice(ys, kk, replace=False) for _ in range(tokens)]).astype(np.int32)
    picks = np.stack([rng.permutation(kk) for _ in range(tokens)]).astype(np.int32)
    weights = rng.random(size=(tokens, kk)).astype(F)
    args = dict(y=y, slots=slots, picks=picks, weights=weights, tokens=tokens, cols=cols, kk=kk)
    got = run('moe_combine_cols_bf16', out=np.full((tokens + 1, cols), 7, F), chunks=(cols + 255) // 256, **args)['out']
    want = run('moe_combine_rows_bf16', out=np.full((tokens + 1, cols), 7, F), **args)['out']
    bits_equal(got, want)
    assert (got[tokens] == 7).all()


def serial_plan(offsets, experts, tiles_max):
    """fp8_gemm_grouped_plan.vx's table: lane 0 walks the experts in order, an entry for each 64 rows of an expert,
    at most tiles_max of them; the ranges past the last entry are empty."""
    entries, ranges = [], np.zeros((tiles_max, 2), np.int32)
    for e in range(experts):
        start, end = int(offsets[e]), int(offsets[e + 1])
        for j in range((end - start + 63) // 64):
            if len(entries) < tiles_max:
                ranges[len(entries)] = (start + 64 * j, min(start + 64 * (j + 1), end))
                entries.append((e, start + 64 * j, end))
    return np.array(entries, np.int32).reshape(-1, 3), ranges


@pytest.mark.parametrize('experts,counts,tiles_max', [
    (257, 'decode16', 144),        # a batched step of 16 tokens, top 8 and the shared expert: the batched pass's bound
    (257, 'decode16', 60),         # a bound below the tiles: the first 60 entries, as the serial plan
    (257, 'prefill', 545),         # 2,048 tokens, a bucket's bound: ceil(capacity / 64) + experts
    (5, [0, 130, 0, 64, 1], 9),    # empty experts, one of three tiles, one exactly a tile
    (1024, 'sparse', 1100),        # the most experts the kernel takes
    (3, [0, 0, 0], 4),             # no rows: no entries, every range empty
])
def test_moe_tile_plan_is_the_serial_plans_table(run, experts, counts, tiles_max):
    rng = np.random.default_rng(experts + tiles_max)
    if counts == 'decode16':
        ids = np.concatenate([rng.choice(256, 8, replace=False) for _ in range(16)] + [np.full(16, 256)])
        counts = np.bincount(ids, minlength=experts)
    elif counts == 'prefill':
        ids = np.concatenate([rng.choice(256, 8, replace=False) for _ in range(2048)] + [np.full(2048, 256)])
        counts = np.bincount(ids, minlength=experts)
    elif counts == 'sparse':
        counts = np.where(rng.random(experts) < 0.3, rng.integers(1, 200, experts), 0)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    tiles = np.full((tiles_max + 1, 4), -7, np.int32)
    ranges = np.full((tiles_max, 2), -7, np.int32)
    got = run('moe_tile_plan', tiles=tiles, ranges=ranges, offsets=offsets, experts=experts, tiles_max=tiles_max)
    entries, want_ranges = serial_plan(offsets, experts, tiles_max)
    assert got['tiles'][0][0] == len(entries)
    np.testing.assert_array_equal(got['tiles'][1:1 + len(entries), :3], entries)
    np.testing.assert_array_equal(got['tiles'][1:1 + len(entries), 3], 0)
    np.testing.assert_array_equal(got['ranges'], want_ranges)
