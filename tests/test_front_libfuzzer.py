"""Each libFuzzer target of front/fuzz runs every input of front/fuzz/corpus with no crash, panic or leak.

front/fuzz/build.sh builds the targets into front/build/fuzz (vxc, mlir-translate, and clang with libFuzzer and
AddressSanitizer, whose LeakSanitizer stops on memory that is never freed); without a build, the tests skip.
front/fuzz/run.sh fuzzes for longer. The corpus keeps each input that found a bug:
- http/lf-and-nul-in-path: a bare LF and NULs in a request line, which parse_head took into the path; it now
  refuses a control byte in a head (RFC 9110, 5.5);
- json/null-literal-leak: `null`, whose parse leaked the temporary of `&lit("true" as *const u8, 4)` (Vx#4591);
- request/stream-options-leak: stream_options, whose check leaked the temporary of
  `same(&options[i].key, &lit(...))` (an argument after a borrow through an index; tests/test_vx_leaks.py).
"""
import re
import subprocess
from pathlib import Path

import pytest

FRONT = Path(__file__).resolve().parents[1] / 'front'
TARGETS = sorted(p.stem for p in (FRONT / 'fuzz').glob('*.vx'))


def test_every_target_has_seeds():
    assert len(TARGETS) == 7
    for name in TARGETS:
        assert any((FRONT / 'fuzz' / 'corpus' / name).iterdir()), name


@pytest.mark.parametrize('name', TARGETS)
def test_target_runs_its_corpus_clean(name):
    binary = FRONT / 'build' / 'fuzz' / f'fuzz-{name}'
    if not binary.exists():
        pytest.skip(f'{binary} is not built: front/fuzz/build.sh')
    out = subprocess.run([str(binary), '-runs=0', str(FRONT / 'fuzz' / 'corpus' / name)], capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-4000:]
    assert re.search(r'^Done [0-9]+ runs', out.stderr, re.M), out.stderr[-2000:]
