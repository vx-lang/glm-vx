"""Write front/fuzz/small-tokenizer.json, the tokenizer the encode and detok fuzz targets load: GLM-5.3's
tokenizer.json with its pre-tokenizer, decoder and added tokens, the 256 byte tokens and its first MERGES merges
whose two halves are already tokens (GLM's merges are not in that order), renumbered 0..n.

    python3 front/fuzz/make_small_tokenizer.py GLM_TOKENIZER_JSON [MERGES]
"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().with_name('small-tokenizer.json')


def bytes_to_unicode():
    """GPT-2's byte-level alphabet: the character that stands for each byte."""
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for _, c in sorted(zip(bs, cs))]


def main():
    glm = json.loads(Path(sys.argv[1]).read_text())
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    vocab, merges = glm['model']['vocab'], glm['model']['merges']
    have = set(bytes_to_unicode())
    chosen = set()
    while len(chosen) < count:
        grew = False
        for rank, (a, b) in enumerate(merges):
            if rank not in chosen and a in have and b in have and a + b in vocab:
                chosen.add(rank)
                have.add(a + b)
                grew = True
                if len(chosen) == count:
                    break
        if not grew:
            break
    tokens = sorted(have, key=lambda t: vocab[t])
    small = dict(glm)
    small['model'] = dict(glm['model'], vocab={t: i for i, t in enumerate(tokens)},
                          merges=[merges[r] for r in sorted(chosen)])
    small['added_tokens'] = [dict(a, id=len(tokens) + i) for i, a in enumerate(glm['added_tokens'])]
    OUT.write_text(json.dumps(small, ensure_ascii=False, separators=(',', ':')) + '\n')
    print(f'{OUT.name}: {len(tokens)} tokens, {len(chosen)} merges, {len(small["added_tokens"])} added, '
          f'{OUT.stat().st_size} bytes')


if __name__ == '__main__':
    main()
