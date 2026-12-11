"""The three source trees of this benchmark, from a glm-vx checkout: main (as it is), allptx (every served kernel
that once had hand-written PTX, with that PTX back) and allvx (every served kernel that keeps PTX on main, as Vx).
Each tree is `git archive REV`; the old PTX comes from the commits before each conversion, with each
`return mlir!(` block wrapped in `unsafe { }` as Vx main #3803 needs (e0eabd5 did the same to main's files).

    python3 make_variants.py --repo ~/go/glm-vx --rev 9f2a8b7 --out DIR

Then build each tree's kernels with the same vxc (see README.md)."""
import argparse
import io
import subprocess
import tarfile
from pathlib import Path


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True).stdout


def wrap_unsafe(src):
    """Every `return mlir!( ... ) { ... }` not yet in `unsafe { }`, wrapped (braces in "strings" ignored)."""
    out, i = [], 0
    while True:
        j = src.find('mlir!(', i)
        if j < 0:
            out.append(src[i:])
            return ''.join(out)
        if src[max(0, j - 9):j].endswith('unsafe { ') or not src[max(0, j - 7):j].endswith('return '):
            out.append(src[i:j + 6])
            i = j + 6
            continue
        out.append(src[i:j])
        out.append('unsafe { ')
        k, depth = j + len('mlir!'), 0
        while True:  # the (...) arguments
            c = src[k]
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
                if depth == 0:
                    break
            k += 1
        k = src.index('{', k)
        depth, quoted = 0, False
        while True:  # the { ... } body
            c = src[k]
            if c == '"' and src[k - 1] != '\\':
                quoted = not quoted
            elif not quoted and c == '{':
                depth += 1
            elif not quoted and c == '}':
                depth -= 1
                if depth == 0:
                    break
            k += 1
        out.append(src[j:k + 1] + ' }')
        i = k + 1


def swap(path, old, new, count=1):
    t = path.read_text()
    assert t.count(old) == count, (str(path), old[:70], t.count(old))
    path.write_text(t.replace(old, new))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--rev', default='main')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    show = lambda rev, path: git(a.repo, 'show', f'{rev}:{path}').decode()
    for t in ('main', 'allptx', 'allvx'):
        d = a.out / t
        d.mkdir(parents=True)
        tarfile.open(fileobj=io.BytesIO(git(a.repo, 'archive', a.rev))).extractall(d)

    # allptx -------------------------------------------------------------------------------------------------------
    P = a.out / 'allptx'
    im, fg = P / 'gpu/spawn/index_mma', P / 'gpu/spawn/fp8_gemm'
    # index_q_bf16_at and index_scores_chunk_at before 3adb247 / 2bbe27d (llvm and nvvm ops in place of inline PTX)
    (im / 'index_q_bf16_at.vx').write_text(wrap_unsafe(show('3adb247^', 'gpu/spawn/index_mma/index_q_bf16_at.vx')))
    (im / 'index_scores_chunk_at.vx').write_text(wrap_unsafe(show('2bbe27d^', 'gpu/spawn/index_mma/index_scores_chunk_at.vx')))
    swap(im / 'build.sh', '"$PYTHON" gpu/spawn/index_mma/gen_index_chunk.py --check\n',
         "# allptx: index_q_bf16_at and index_scores_chunk_at are their PTX versions, not gen_index_chunk.py's\n")
    # index_scores_mma_hist_at's warp body as inline PTX (b19985a made it ops), and match.any.sync and popc as
    # inline PTX (75986e1 made them ops) in all the _hist kernels
    g = im / 'gen_index_mma.py'
    swap(g, "'index_scores_mma_hist_at.vx': hist_variant(source(ops=True), 'index_scores_mma')",
         "'index_scores_mma_hist_at.vx': hist_variant(source(), 'index_scores_mma')")
    swap(g, '''  return unsafe { mlir!( inputs : (%x = x : i32), returns : i32, dialects : ["llvm", "nvvm"], ensures : [writes_only()]) {
    %all = llvm.mlir.constant(-1 : i32) : i32
    %r = nvvm.match.sync any %all, %x : i32 -> i32''', '''  return unsafe { mlir!( inputs : (%x = x : i32), returns : i32, dialects : ["llvm"], ensures : [writes_only()]) {
    %r = llvm.inline_asm has_side_effects "match.any.sync.b32 $0, $1, -1;", "=r,r" %x : (i32) -> i32''')
    swap(g, '    %r = llvm.intr.ctpop(%x) : (i32) -> i32', '    %r = llvm.inline_asm "popc.b32 $0, $1;", "=r,r" %x : (i32) -> i32')
    # the FP8 GEMMs: sm90.vx before 06f62a3 and aad846a (its barrier, TMA and bf16 helpers as ops), and the wgmma
    # before 78de6ba (wgmma as nvvm ops)
    (fg / 'sm90.vx').write_text(wrap_unsafe(show('06f62a3^', 'gpu/spawn/fp8_gemm/sm90.vx')))
    (fg / 'wgmma_m64n128k32.vx').write_text(show('78de6ba^', 'gpu/spawn/fp8_gemm/wgmma_m64n128k32.vx'))
    (fg / 'gen_fp8_gemm.py').write_text(show('78de6ba^', 'gpu/spawn/fp8_gemm/gen_fp8_gemm.py'))

    # allvx --------------------------------------------------------------------------------------------------------
    V = a.out / 'allvx'
    g = V / 'gpu/spawn/index_mma/gen_index_mma.py'
    # the rows (MTP verify) and slots (batched) kernels with the ops warp body, and %laneid as an nvvm op
    swap(g, "rows_variant(hist_variant(source(), 'index_scores_mma'))",
         "rows_variant(hist_variant(source(ops=True), 'index_scores_mma'))", 2)
    swap(g, '''p += ['%l = llvm.inline_asm has_side_effects "mov.u32 $0, %laneid;", "=r" : () -> i32',''',
         '''p += ['%l = nvvm.read.ptx.sreg.laneid : i32',''')
    # mbarrier.init as nvvm.mbarrier.init
    s = V / 'gpu/spawn/fp8_gemm/sm90.vx'
    swap(s, '''// It stays inline PTX: with nvvm.mbarrier.init, LLVM keeps the 8 barrier addresses in registers
// across the tile loop, and the m64 kernels need 3 more registers.
''', '')
    swap(s, '''  return unsafe { mlir!( inputs : (%b = bar : i64, %c = count : i32), returns : i32, dialects : ["llvm", "arith"], ensures : [writes_only()]) {
    llvm.inline_asm has_side_effects "mbarrier.init.shared::cta.b64 [$0], $1;", "l,r" %b, %c : (i64, i32) -> ()''',
         '''  return unsafe { mlir!( inputs : (%b = bar : i64, %c = count : i32), returns : i32, dialects : ["nvvm", "llvm", "arith"], ensures : [writes_only()]) {
    // mbarrier.init.shared.b64 [bar], count
    %bp = llvm.inttoptr %b : i64 to !llvm.ptr<3>
    nvvm.mbarrier.init %bp, %c : !llvm.ptr<3>, i32''')
    # fp8_moe_vxmm16_down_at's routing in plain Vx (57de5ff; 221956e put the PTX helper back)
    (V / 'gpu/spawn/moe_mma/fp8_moe_vxmm16_down_at.vx').write_text(show('57de5ff', 'gpu/spawn/moe_mma/fp8_moe_vxmm16_down_at.vx'))

    for t in ('allptx', 'allvx'):  # regenerate what the edited generators write
        for gen in ('gpu/spawn/index_mma/gen_index_mma.py', 'gpu/spawn/fp8_gemm/gen_fp8_gemm.py'):
            subprocess.run(['python3', gen], cwd=a.out / t, check=True)
    print(f'{a.out}: main, allptx, allvx')


if __name__ == '__main__':
    main()
