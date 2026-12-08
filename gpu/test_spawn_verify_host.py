"""The MTP verify step's attention kernels over forward_many's rows (#63, item 8) on the CPU through Vx's own runtime
(gpu/spawn/host.py): each is the decode kernel it repeats a row at a time, bit for bit, with every row's position,
counts and cos and sin read from forward_many's input rows (cos, sin, then the int32 step buffer [position, tokens,
count, splits]).

Skipped unless gpu/spawn/build.sh made the libraries (VX_DISPATCH_LIB set)."""
import numpy as np
import pytest

from gpu.test_spawn_vx_host import F, bits_equal, fp8_matvec4_case, run, to_bf16  # noqa: F401  (run: the fixture)

ROT = 64  # the rope's width: each input row's step buffer starts here


def input_rows(rng, positions, block=128, tokens=None, counts=None, splits=None):
    """forward_many's input rows: [rows, block] float32 with cos at 0.., sin at ROT / 2.. and the step buffer at ROT,
    and the same rows as int32."""
    rows = len(positions)
    steps = np.zeros((rows, block), F)
    angles = rng.normal(size=(rows, ROT // 2)).astype(F)
    steps[:, :ROT // 2], steps[:, ROT // 2:ROT] = np.cos(angles), np.sin(angles)
    at = steps.view(np.int32)
    at[:, ROT] = positions
    at[:, ROT + 1] = [p + 1 for p in positions] if tokens is None else tokens
    if counts is not None:
        at[:, ROT + 2], at[:, ROT + 3] = counts, splits
    return steps, at


def test_kv_cache_rows_at_is_kv_rows_prefill_bf16_at_the_first_rows_position(run):
    # One launch for the verify tokens' cache rows: what kv_rows_prefill_bf16 writes at start + t (each row
    # kv_rows_bf16_at's, gpu/test_spawn_rows_host.py), with start read from the first row's step buffer.
    rng = np.random.default_rng(23)
    rows, rank, start, cap, threads = 5, 512, 4, 12, 256
    compressed = rng.normal(size=(rows, rank + ROT)).astype(F)
    weight = rng.normal(size=rank).astype(F)
    steps, at = input_rows(rng, [start + t for t in range(rows)])
    caches = dict(latents=np.zeros((cap, rank), np.uint16), rope_keys=np.zeros((cap, ROT), np.uint16))
    common = dict(compressed=compressed, weight=weight, steps=steps, rank=rank, rot=ROT, eps=1e-6, threads=threads)
    got = run('kv_cache_rows_at', **caches, at=at, step_at=ROT, rows=rows, positions=cap, **common)
    want = run('kv_rows_prefill_bf16', **caches, start=start, rows=rows, **common)
    np.testing.assert_array_equal(got['latents'], want['latents'])
    np.testing.assert_array_equal(got['rope_keys'], want['rope_keys'])
    assert got['latents'][start:start + rows].any() and not got['latents'][:start].any()
    # A row whose own position is not the first row's + t, or past the caches' rows, writes nothing.
    bad = at.copy()
    bad[2, ROT] = 99
    got = run('kv_cache_rows_at', **caches, at=bad, step_at=ROT, rows=rows, positions=start + 4, **common)
    for t in range(rows):
        written = t not in (2, 4)
        assert got['latents'][start + t].any() == written and got['rope_keys'][start + t].any() == written
        if written:
            np.testing.assert_array_equal(got['latents'][start + t], want['latents'][start + t])


def test_index_key_rows_at_is_index_key_rows_at_the_first_rows_position(run):
    rng = np.random.default_rng(29)
    rows, dim, start, cap, threads = 6, 128, 3, 16, 256
    ik = rng.normal(size=(rows, dim)).astype(F)
    weight, bias = rng.normal(size=dim).astype(F), rng.normal(size=dim).astype(F)
    steps, at = input_rows(rng, [start + t for t in range(rows)])
    common = dict(ik=ik, weight=weight, bias=bias, steps=steps, rows=rows, dim=dim, rot=ROT, eps=1e-6, threads=threads)
    got = run('index_key_rows_at', keys=np.full((cap, dim), 7, F), at=at, step_at=ROT, positions=cap, **common)['keys']
    want = run('index_key_rows', keys=np.full((cap, dim), 7, F), start=start, **common)['keys']
    bits_equal(got, want)
    assert (got[:start] == 7).all() and (got[start + rows:] == 7).all()
    bad = at.copy()
    bad[1, ROT] = -5
    got = run('index_key_rows_at', keys=np.full((cap, dim), 7, F), at=bad, step_at=ROT, positions=cap, **common)['keys']
    assert (got[start + 1] == 7).all()
    bits_equal(np.delete(got, start + 1, 0), np.delete(want, start + 1, 0))


@pytest.mark.parametrize('heads,real', [(16, 8), (16, 16), (32, 24)])
def test_mla_q_rope_bf16_rows_at_is_mla_q_rope_bf16_at_a_row(run, heads, real):
    # q_latent rows hold the real heads only (fp8_matvec_cols_cvt_rows' output); the padded heads get zeros, as the
    # zero rows of decode's q_latent gave.
    rng = np.random.default_rng(heads + real)
    rows, rank, nope = 3, 512, 8
    qk = nope + ROT
    groups = heads // 16
    q_latent = rng.normal(size=(rows, real * rank)).astype(F)
    x = rng.normal(size=(rows, real * qk)).astype(F)
    steps, _ = input_rows(rng, [9, 10, 11])
    got = run('mla_q_rope_bf16_rows_at', q_t=np.full((rows * groups, 1024, 8), 3, np.uint16),
              qr_t=np.full((rows * groups, 128, 8), 3, np.uint16), q_latent=q_latent, x=x, steps=steps, rows=rows,
              heads=heads, real=real, rank=rank, rope_dim=ROT, x_stride=qk, rope_at=nope)
    for r in range(rows):
        padded = np.zeros(heads * rank, F)
        padded[:real * rank] = q_latent[r]
        one = run('mla_q_rope_bf16_at', q_t=np.full((groups, 1024, 8), 3, np.uint16),
                  qr_t=np.full((groups, 128, 8), 3, np.uint16), q_latent=padded, x=x[r].copy(),
                  cosine=steps[r, :ROT // 2].copy(), sine=steps[r, ROT // 2:ROT].copy(), heads=heads, real=real,
                  rank=rank, rope_dim=ROT, x_stride=qk, rope_at=nope)
        # The real heads bit for bit; the padded heads zeros of either sign (the host build may give the select of the
        # dead heads' rope a sign: nothing reads their results).
        for name in ('q_t', 'qr_t'):
            a, b = got[name][r * groups:(r + 1) * groups], one[name]
            live = np.zeros(a.shape, bool)
            for hh in range(2):  # [g][hh * width + k][h]: head 16 g + 8 hh + h
                width = a.shape[1] // 2 if name == 'qr_t' else 128
                for g in range(groups):
                    for h in range(8):
                        if 16 * g + 8 * hh + h < real:
                            if name == 'qr_t':
                                live[g, hh * width:(hh + 1) * width, h] = True
                            else:
                                for c in range(4):
                                    live[g, (2 * c + hh) * 128:(2 * c + hh + 1) * 128, h] = True
            np.testing.assert_array_equal(a[live], b[live])
            assert not (a[~live] & 0x7FFF).any() and not (b[~live] & 0x7FFF).any()


@pytest.mark.parametrize('heads', [16, 32])
def test_mla_tc_and_merge_rows_are_mla_tc_and_merge_a_row(run, heads):
    # Four verify rows with their own selections, counts and splits: every cached token (as within index_topk), a
    # sparse selection with ids out of range (skipped), nothing, and a full 32 * splits_max. mla_tc_rows_at then
    # mla_flash_merge_rows_at give each row what mla_tc_at then mla_flash_merge_at give it, bit for bit.
    rng = np.random.default_rng(heads + 41)
    rank, cache, topk, splits_max, rows = 512, 300, 256, 8, 4
    groups = heads // 16
    nb = groups * splits_max
    kv, kr = to_bf16(rng.normal(size=(cache, rank))), to_bf16(rng.normal(size=(cache, ROT)))
    q_t = to_bf16(rng.normal(size=(rows * groups * 1024, 8)))
    qr_t = to_bf16(rng.normal(size=(rows * groups * 128, 8)))
    selected = np.full((rows, topk), -3, np.int32)
    selected[0, :200] = np.arange(200)
    selected[1, :33] = rng.integers(0, 201, size=33)
    selected[1, 4], selected[1, 20] = -1, 260  # past the row's tokens: skipped
    selected[3] = rng.integers(0, 203, size=topk)
    positions, counts = [199, 200, 201, 202], [200, 33, 0, 256]
    splits = [max(1, (c + 31) // 32) for c in counts]
    steps, at = input_rows(rng, positions, counts=counts, splits=splits)
    scale = F(72 ** -0.5)
    common = dict(cache_latent=kv, cache_rope=kr, heads=heads, rank=rank, rope_dim=ROT, selection_stride=0,
                  splits_max=splits_max, scale=scale)
    got = run('mla_tc_rows_at', numerator=np.zeros((rows * nb * 16, rank), F), stats=np.zeros((rows * nb, 32), F),
              q_t=q_t, qr_t=qr_t, selected=selected, at=at, step_at=ROT, rows=rows, **common)
    merged = run('mla_flash_merge_rows_at', out=np.full((rows * heads, rank), 7, F),
                 numerator=got['numerator'].reshape(rows * groups, splits_max, 16 * rank),
                 stats=got['stats'].reshape(rows * groups, splits_max, 32), at=at, step_at=ROT, rows=rows, heads=heads,
                 rank=rank, splits_max=splits_max)['out']
    for r in range(rows):
        step = at[r, ROT:ROT + 4].copy()
        one = run('mla_tc_at', numerator=np.zeros((nb * 16, rank), F), stats=np.zeros((nb, 32), F),
                  q_t=q_t[r * groups * 1024:(r + 1) * groups * 1024].copy(),
                  qr_t=qr_t[r * groups * 128:(r + 1) * groups * 128].copy(), selected=selected[r].copy(), step=step,
                  **common)
        bits_equal(got['numerator'][r * nb * 16:(r + 1) * nb * 16], one['numerator'])
        bits_equal(got['stats'][r * nb:(r + 1) * nb], one['stats'])
        out = run('mla_flash_merge_at', out=np.full((heads, rank), 7, F),
                  numerator=one['numerator'].reshape(groups, splits_max, 16 * rank),
                  stats=one['stats'].reshape(groups, splits_max, 32), step=step, heads=heads, rank=rank,
                  splits_max=splits_max)['out']
        bits_equal(merged[r * heads:(r + 1) * heads], out)
    assert np.abs(merged[:heads]).max() > 0 and not merged[2 * heads:3 * heads].any()  # row 2 selects nothing


def test_fp8_matvec_cols_cvt_rows_is_cols_cvt_a_row(run):
    # The query absorb of each row's x (x_rows apart), its outputs back to back.
    groups, cols, depth, period, offset, x_stride, rows = 3, 256, 40, 64, 8, 48, 4
    x_rows = groups * x_stride + 5
    weight, scales, _, _ = fp8_matvec4_case(groups * period, cols, 61)
    x = np.random.default_rng(61).normal(size=rows * x_rows).astype(F)
    args = dict(weight=weight.view(np.uint32).reshape(-1), scales=scales.reshape(-1), groups=groups, cols=cols,
                depth=depth, period=period, offset=offset, x_stride=x_stride)
    got = run('fp8_matvec_cols_cvt_rows_ref', out=np.full(rows * groups * cols, 7, F), x=x, rows=rows, x_rows=x_rows,
              **args)['out']
    for r in range(rows):
        one = run('fp8_matvec_cols_cvt_ref', out=np.full(groups * cols, 7, F), x=x[r * x_rows:(r + 1) * x_rows].copy(),
                  **args)['out']
        bits_equal(got[r * groups * cols:(r + 1) * groups * cols], one)


def test_fp8_matvec_heads_cvt_rows_is_heads_cvt_a_row(run):
    # The value absorb of each token's attended latents (x_rows apart), its outputs back to back; rows % 16 == 0 or
    # nothing is written.
    heads, nope, value, cols, tokens = 3, 64, 96, 128, 4
    period, rows = nope + value, heads * value
    x_rows = heads * cols + 7
    weight, scales, _, _ = fp8_matvec4_case(heads * period, cols, 67)
    x = np.random.default_rng(67).normal(size=tokens * x_rows).astype(F)
    args = dict(weight=weight.view(np.uint32).reshape(-1), scales=scales.reshape(-1), cols=cols, group=value,
                x_stride=cols, period=period, offset=nope)
    got = run('fp8_matvec_heads_cvt_rows_ref', out=np.full(tokens * rows, 7, F), x=x, tokens=tokens, x_rows=x_rows,
              rows=rows, **args)['out']
    for r in range(tokens):
        one = run('fp8_matvec_heads_cvt_ref', out=np.full(rows, 7, F), x=x[r * x_rows:(r + 1) * x_rows].copy(),
                  rows=rows, **args)['out']
        bits_equal(got[r * rows:(r + 1) * rows], one)
    odd = run('fp8_matvec_heads_cvt_rows_ref', out=np.full(tokens * 72, 7, F), x=x, tokens=tokens, x_rows=x_rows,
              rows=72, **{**args, 'group': 24, 'period': 88, 'offset': 64})['out']
    bits_equal(odd, np.full(tokens * 72, 7, F))
