"""No Vx source lends the value of `f()?`: an argument `&f(...)?` that unwraps a call's `Result`.

Inside an `if`, vxc never frees that value (vx-lang/Vx#4814, open), so a loop that does it keeps each one: securl's
HTTP/2 upload kept every 16 KiB piece of its file. Bind the value to a name first, which frees it:

    let text = read_in(dir, &json)?;         // not parse_manifest(&read_in(dir, &json)?)?
    let manifest = parse_manifest(&text)?;

The rule is securl's tools/check-vx-leaks.sh, here for every call, `if` or not, also `&mut f()?` and a call over
several lines; comments and string literals are skipped.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The Vx that glm-vx builds. evidence/ and docs/ keep old sources as they were run; build/ folders are generated.
SOURCES = ('front', 'reader', 'host', 'gpu', 'kernels')
LEND = re.compile(r'&(?:mut\s+)?[A-Za-z_][\w.:<>]*\(')


def code_only(source):
    """`source` with each comment and the inside of each string literal made spaces, newlines kept."""
    out, i, n = list(source), 0, len(source)
    while i < n:
        if source.startswith('//', i):
            while i < n and source[i] != '\n':
                out[i] = ' '
                i += 1
        elif source[i] == '"':
            i += 1
            while i < n and source[i] != '"':
                step = 2 if source[i] == '\\' else 1
                for j in range(i, min(i + step, n)):
                    if source[j] != '\n':
                        out[j] = ' '
                i += step
            i += 1
        else:
            i += 1
    return ''.join(out)


def lent_unwraps(source):
    """(line, text) of each `&f(...)?` in `source`."""
    code, found = code_only(source), []
    for m in LEND.finditer(code):
        if m.start() > 0 and code[m.start() - 1] == '&':
            continue  # `a &&f(x)?`: a logical and, not a lend
        depth, i = 1, m.end()
        while i < len(code) and depth:
            depth += {'(': 1, ')': -1}.get(code[i], 0)
            i += 1
        while i < len(code) and code[i] in ' \t\n':
            i += 1
        if depth == 0 and i < len(code) and code[i] == '?':
            found.append((source.count('\n', 0, m.start()) + 1, ' '.join(source[m.start():i + 1].split())))
    return found


def vx_files():
    for top in SOURCES:
        for path in sorted((ROOT / top).rglob('*.vx*')):
            if path.name.endswith(('.vx', '.vx.in')) and 'build' not in path.relative_to(ROOT).parts:
                yield path


def test_the_check_sees_each_form():
    assert lent_unwraps('  let m = parse(&read_in(dir, &json)?)?;\n') == [(1, '&read_in(dir, &json)?')]
    assert lent_unwraps('if x {\n  total = total + size(&make(16384)?);\n}\n') == [(2, '&make(16384)?')]
    assert lent_unwraps('send(&mut body.piece(at,\n    end)?)?;\n') == [(1, '&mut body.piece(at, end)?')]
    assert lent_unwraps('f(&Vec<u8>::from(g(")")?)?.len());\n') == [(1, '&Vec<u8>::from(g(")")?)?')]
    assert lent_unwraps('let v = make(1)?;\nsize(&v);\nok(&make(1));\n') == []
    assert lent_unwraps('if a &&f(x)? {}\n// size(&make(1)?)\nsay("&make(1)?");\n') == []


def test_no_vx_source_lends_an_unwrapped_value():
    files, found = 0, []
    for path in vx_files():
        files += 1
        found += [f'{path.relative_to(ROOT)}:{line}: {text}' for line, text in lent_unwraps(path.read_text())]
    assert files > 200
    assert not found, ('these lend the value of f()?, which vxc can leak (Vx#4814); bind it to a name first:\n'
                       + '\n'.join(found))
