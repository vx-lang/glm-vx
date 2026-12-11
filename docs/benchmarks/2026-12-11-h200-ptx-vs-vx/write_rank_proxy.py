"""validation/write_proxy with about one 8-way TP rank's geometry: GLM-5.3's config cut to --layers (and --mtp), with
intermediate_size and moe_intermediate_size divided by 8, as gpu/tp.ShardedModel gives rank r of 8, and 16 heads (64 / 4):
a rank of 8 holds 8 heads, which mla_flash_at / mla_tc_at pad to 16 tile rows, and one GPU takes no padding (ResidentGLM
and glm_decode refuse it). At --tp 1 on one GPU the experts get one rank's shapes, the attention twice a rank's heads
(mla_tc and batched decode run: 16 heads or fewer), with no collectives; lm_head keeps the whole vocabulary. A scratch
tool for the one-GPU session, not part of the repo.

  PYTHONPATH=REPO python write_rank_proxy.py --output DIR --layers 4 --mtp [--tokenizer-dir SNAPSHOT]
"""
import sys

import validation.write_proxy as w

_config = w.proxy_config


def rank_config(layers, mtp=False, base=None, fmt='fp8'):
    c = _config(layers, mtp, base, fmt)
    for key, by in (('num_attention_heads', 4), ('num_key_value_heads', 4), ('intermediate_size', 8),
                    ('moe_intermediate_size', 8)):
        if key in c:
            assert int(c[key]) % by == 0, key
            c[key] = int(c[key]) // by
    return c


w.proxy_config = rank_config
sys.exit(w.main())
