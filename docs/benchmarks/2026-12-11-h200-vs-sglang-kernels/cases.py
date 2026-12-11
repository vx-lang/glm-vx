"""The inputs both sides of this benchmark run on, and the float64 reference of what they compute.

One TP8 rank of GLM-5.3 (metadata/config.json): hidden 6144, 256 routed experts + 1 shared (257 stacked, the shared
one last, as SGLang fuses it), expert width 2048 / 8 = 256, 8 routed experts a token + the shared one, block FP8
weights (e4m3 codes, one f32 scale a 128 x 128 block). The dense Linears are the ones every layer runs at decode:
q_a + kv_a in one matrix (SGLang's fused_qkv_a_proj_with_mqa, glm-vx's fp8_matvec_cvt_tiles3), q_b and o_proj
(8 heads of 256 a rank) and the indexer's wq_b (32 heads of 128, on the layers with their own indexer).

    python3 cases.py make DIR     # writes DIR/*.npy once (numpy only); both sides load them
    python3 cases.py ref DIR      # DIR/ref-*.npy: the float64 reference outputs for M = 1 .. 16 tokens

Weights: each code is the e4m3 value nearest a N(0, 110) draw (so a block's largest values reach about 448, as
quantizing a real weight block does), each block's scale U(1.5e-4, 2.5e-4) (weights of about N(0, 0.02)).
Tokens: x ~ N(0, 1) rounded to bf16 (SGLang's input is bf16; glm-vx's f32 x holds the same values).
Routing: 8 distinct routed experts a token, weights U(0.05, 0.3) normalised to sum to 2.5 (GLM-5.3's
routed_scaling_factor), and the shared expert with weight 1.0."""
import sys
from pathlib import Path

import numpy as np

HIDDEN, INTER, EXPERTS, TOPK, MMAX = 6144, 256, 257, 9, 16
SCALING = 2.5
# name: (rows N, cols K, the input it reads)
DENSE = {'qkv_a': (2048 + 576, HIDDEN, 'x'), 'q_b': (8 * 256, 2048, 'xq'),
         'wq_b': (32 * 128, 2048, 'xq'), 'o_proj': (HIDDEN, 8 * 256, 'xo')}
QA_ROWS = 2048  # qkv_a's first 2048 rows are q_a, the other 576 kv_a


def e4m3_values():
    """The value of every e4m3fn code 0..255 (NaN for 0x7f and 0xff); gpu/fp8_quant.py's table."""
    c = np.arange(256)
    e, m = (c >> 3) & 15, c & 7
    mag = np.where(e == 0, m / 512.0, (8 + m) * 2.0 ** (e - 7) / 8.0)
    mag = np.where((e == 15) & (m == 7), np.nan, mag)
    return np.where(c & 128, -mag, mag)


def _codes_like(rng, shape, sigma=110.0):
    vals = e4m3_values()
    keep = np.array([c for c in range(256) if np.isfinite(vals[c]) and c != 0x80])  # no NaN, no -0
    order = np.argsort(vals[keep])
    sv, sc = vals[keep][order], keep[order].astype(np.uint8)
    mids = (sv[1:] + sv[:-1]) / 2
    return sc[np.searchsorted(mids, rng.standard_normal(shape, dtype=np.float32) * sigma)]


def _bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000  # round to nearest even
    return u.view(np.float32)


def _scales(rng, rows, cols, lead=()):
    return rng.uniform(1.5e-4, 2.5e-4, size=(*lead, -(-rows // 128), -(-cols // 128))).astype(np.float32)


def make(d, seed=1):
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for name, rows, cols in (('gate', INTER, HIDDEN), ('up', INTER, HIDDEN), ('down', HIDDEN, INTER)):
        codes = np.empty((EXPERTS, rows, cols), np.uint8)
        for e in range(EXPERTS):
            codes[e] = _codes_like(rng, (rows, cols))
        np.save(d / f'moe_{name}.npy', codes)
        np.save(d / f'moe_{name}_scales.npy', _scales(rng, rows, cols, (EXPERTS,)))
    for name, (rows, cols, _) in DENSE.items():
        np.save(d / f'{name}.npy', _codes_like(rng, (rows, cols)))
        np.save(d / f'{name}_scales.npy', _scales(rng, rows, cols))
    np.save(d / 'x.npy', _bf16(rng.standard_normal((MMAX, HIDDEN))))
    np.save(d / 'xq.npy', _bf16(rng.standard_normal((MMAX, 2048))))
    np.save(d / 'xo.npy', _bf16(rng.standard_normal((MMAX, 2048))))
    ids = np.empty((MMAX, TOPK), np.int32)
    weights = np.empty((MMAX, TOPK), np.float32)
    for t in range(MMAX):
        ids[t, :8] = rng.choice(EXPERTS - 1, size=8, replace=False)
        w = rng.uniform(0.05, 0.3, size=8)
        weights[t, :8] = w / w.sum() * SCALING
    ids[:, 8], weights[:, 8] = EXPERTS - 1, 1.0
    np.save(d / 'ids.npy', ids)
    np.save(d / 'weights.npy', weights)
    print(f'{d}: inputs written (seed {seed})')


def load(d, name, mmap=True):
    return np.load(Path(d) / f'{name}.npy', mmap_mode='r' if mmap else None)


def dequant(codes, scales):
    """float64 values of a block-FP8 matrix [rows, cols] with scales [ceil(rows / 128), ceil(cols / 128)]."""
    rows, cols = codes.shape
    full = np.repeat(np.repeat(scales.astype(np.float64), 128, 0), 128, 1)[:rows, :cols]
    return e4m3_values()[np.asarray(codes)] * full


def ref(d):
    """float64 outputs for all MMAX tokens (the first M rows are the reference at M tokens): the MoE (each token's 9
    experts, silu(gate x) * (up x), weighted sum of down) and each dense Linear."""
    d = Path(d)
    x, ids, weights = load(d, 'x', False).astype(np.float64), load(d, 'ids', False), load(d, 'weights', False)
    g, gs, u, us, dn, ds = (load(d, f'moe_{n}') for n in ('gate', 'gate_scales', 'up', 'up_scales', 'down', 'down_scales'))
    cache = {}

    def expert(e):
        if e not in cache:
            cache[e] = (dequant(g[e], gs[e]), dequant(u[e], us[e]), dequant(dn[e], ds[e]))
        return cache[e]
    out = np.zeros((MMAX, HIDDEN))
    for t in range(MMAX):
        for j in range(TOPK):
            wg, wu, wd = expert(int(ids[t, j]))
            a, b = wg @ x[t], wu @ x[t]
            out[t] += weights[t, j] * (wd @ (a / (1 + np.exp(-a)) * b))
    np.save(d / 'ref-moe.npy', out)
    for name, (rows, cols, xin) in DENSE.items():
        w = dequant(load(d, name), load(d, f'{name}_scales'))
        np.save(d / f'ref-{name}.npy', load(d, xin, False).astype(np.float64) @ w.T)
    print(f'{d}: reference outputs written')


if __name__ == '__main__':
    {'make': make, 'ref': ref}[sys.argv[1]](Path(sys.argv[2]))
