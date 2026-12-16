"""The generated kernel sources in git are their generators' output. The build compiles the sources as they are
(it needs no Python); this runs each generator's --check, as the build scripts did before."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
GENERATORS = ['gen_topk_bitmap_stats.py', 'gen_topk_bitmap_rows.py', 'fp8_gemm/gen_fp8_gemm.py', 'index_mma/gen_index_mma.py',
              'index_mma/gen_topk_hist.py', 'index_mma/gen_index_chunk.py', 'moe_mma/gen_moe_mma.py']


@pytest.mark.parametrize('generator', GENERATORS)
def test_generated_sources_are_current(generator):
    result = subprocess.run([sys.executable, str(HERE / generator), '--check'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
