"""No Vx source has a temporary that Vx before 0f2d71c31 never frees. glm-vx builds with baf1aa9ec, which frees all
three forms below; the check stays, as securl's does, because every Vx release up to v0.0.7 leaks forms 1 and 3.

1. An argument `&f(...)?`, which lends the value that unwraps a call's `Result`. Inside an `if`, vxc never frees it
   (vx-lang/Vx#4814; it frees it since 0f2d71c31, vx-lang/Vx#5019), so a loop that does it keeps each one: securl's
   HTTP/2 upload kept every 16 KiB piece of its file. securl refuses it with tools/check-vx-leaks.sh; here it is
   refused for every call, `if` or not, also `&mut f()?` and a call over several lines.
2. A borrowed temporary, `&f(...)` or the receiver in `f(...).g`, that an `as` conversion is in or around:
   `&lit("text" as *const u8, 4)`, `&make(n as i32)`, `size(&make(n)) as i64`. vxc's drops stop at an `as`, so the
   temporary is never dropped (fixed in Vx by 599cfd035, vx-lang/Vx#4591, after 8b955de6e).
3. A borrowed temporary argument after one that borrows through an index: `same(&options[i].key, &lit("x", 1))`
   leaks the `lit`, and `same(&lit("x", 1), &options[i].key)` does not (8b955de6e, v0.0.7 and 41cb269; fixed by
   0f2d71c31, vx-lang/Vx#5019).

With 8b955de6e the front end leaked 784 bytes a request through forms 2 and 3; the fuzzers' LeakSanitizer found them
(front/fuzz).

Bind the value to a name first, which frees it, or pass a string literal bare, with no `as` (`lit("text", 4)`):

    let text = read_in(dir, &json)?;         // not parse_manifest(&read_in(dir, &json)?)?
    let manifest = parse_manifest(&text)?;

Comments and string literals are skipped.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The Vx that glm-vx builds. evidence/ and docs/ keep old sources as they were run; build/ folders are generated.
SOURCES = ('front', 'reader', 'host', 'gpu', 'kernels')
LEND = re.compile(r'&(?:mut\s+)?[A-Za-z_][\w.:<>]*\(')
CALL = re.compile(r'(?<![\w&])[A-Za-z_][\w:<>]*\(')
AS = re.compile(r'\bas\b')
IDENT = re.compile(r'[A-Za-z_]\w*')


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


def close_of(code, i):
    """The index just past the `)` that closes the `(` before `i`, or -1."""
    depth = 1
    while i < len(code) and depth:
        depth += {'(': 1, ')': -1}.get(code[i], 0)
        i += 1
    return i if depth == 0 else -1


def skip_space(code, i):
    while i < len(code) and code[i] in ' \t\n':
        i += 1
    return i


def line_and_text(source, start, end):
    return source.count('\n', 0, start) + 1, ' '.join(source[start:end].split())


def lent_unwraps(source):
    """(line, text) of each `&f(...)?` in `source`."""
    code, found = code_only(source), []
    for m in LEND.finditer(code):
        if m.start() > 0 and code[m.start() - 1] == '&':
            continue  # `a &&f(x)?`: a logical and, not a lend
        end = close_of(code, m.end())
        i = skip_space(code, end) if end > 0 else -1
        if i > 0 and i < len(code) and code[i] == '?':
            found.append(line_and_text(source, m.start(), i + 1))
    return found


def after_postfix(code, i):
    """Past the `?`, `.field` and `.method(...)` that follow index `i`."""
    while True:
        k = skip_space(code, i)
        if k < len(code) and code[k] == '?':
            i = k + 1
        elif k < len(code) and code[k] == '.' and IDENT.match(code, k + 1):
            i = IDENT.match(code, k + 1).end()
            if i < len(code) and code[i] == '(':
                i = close_of(code, i + 1)
                if i < 0:
                    return len(code)
        else:
            return k


def temporaries_by_as(source):
    """(line, text) of each borrowed temporary, `&f(...)` or a receiver `f(...).g`, that an `as` is in or around."""
    code, found = code_only(source), []
    groups, stack = [], []
    for i, c in enumerate(code):
        if c == '(':
            stack.append(i)
        elif c == ')' and stack:
            groups.append((stack.pop(), i + 1))
    temporaries = []
    for m in LEND.finditer(code):
        if m.start() == 0 or code[m.start() - 1] != '&':
            end = close_of(code, m.end())
            if end > 0:
                temporaries.append((m.start(), end))
    for m in CALL.finditer(code):
        end = close_of(code, m.end())
        if end > 0:
            k = skip_space(code, end)
            if k < len(code) and code[k] == '.' and IDENT.match(code, k + 1):
                temporaries.append((m.start(), end))
    for start, end in sorted(set(temporaries)):
        inside = AS.search(code, start, end) is not None
        around = any(AS.match(code, after_postfix(code, close)) for open_, close in groups
                     if open_ < start and close >= end) or AS.match(code, after_postfix(code, end)) is not None
        if inside or around:
            found.append(line_and_text(source, start, end))
    return found


def arguments(code, open_):
    """(start, end) of each argument of the call whose `(` is at `open_`, split at its top-level commas."""
    out, depth, angle, start, i = [], 0, 0, open_ + 1, open_ + 1
    while i < len(code):
        c = code[i]
        if c in '([{':
            depth += 1
        elif c in ')]}':
            if depth == 0:
                out.append((start, i))
                return out
            depth -= 1
        elif c == '<' and i > 0 and (code[i - 1].isalnum() or code[i - 1] == '_'):
            angle += 1  # a type's arguments, as in Result<i32, i32>::Ok(x): no space before `<`
        elif c == '>' and angle and code[i - 1] != '-':
            angle -= 1
        elif c == ',' and depth == 0 and angle == 0:
            out.append((start, i))
            start = i + 1
        i += 1
    return out


INDEX_BORROW = re.compile(r'\s*&(?:mut\s+)?[A-Za-z_][\w.]*\s*\[')
CALL_BORROW = re.compile(r'\s*&(?:mut\s+)?[A-Za-z_][\w.:<>]*\(')


def temporaries_after_index_borrows(source):
    """(line, text) of each borrowed temporary argument `&f(...)` after an argument that borrows through an
    index, `&a[i]` or `&a[i].field`, in the same call."""
    code, found = code_only(source), []
    for m in re.finditer(r'[\w>]\(', code):
        args = arguments(code, m.end() - 1)
        indexed = False
        for start, end in args:
            if indexed and CALL_BORROW.match(code, start) and close_of(code, CALL_BORROW.match(code, start).end()) == \
                    len(code[:end].rstrip()):
                s = CALL_BORROW.match(code, start).start() + len(code[start:end]) - len(code[start:end].lstrip())
                found.append(line_and_text(source, s, len(code[:end].rstrip())))
            if INDEX_BORROW.match(code, start):
                indexed = True
    return found


def vx_files():
    for top in SOURCES:
        for path in sorted((ROOT / top).rglob('*.vx*')):
            if path.name.endswith(('.vx', '.vx.in')) and 'build' not in path.relative_to(ROOT).parts:
                yield path


def test_the_check_sees_each_unwrap():
    assert lent_unwraps('  let m = parse(&read_in(dir, &json)?)?;\n') == [(1, '&read_in(dir, &json)?')]
    assert lent_unwraps('if x {\n  total = total + size(&make(16384)?);\n}\n') == [(2, '&make(16384)?')]
    assert lent_unwraps('send(&mut body.piece(at,\n    end)?)?;\n') == [(1, '&mut body.piece(at, end)?')]
    assert lent_unwraps('f(&Vec<u8>::from(g(")")?)?.len());\n') == [(1, '&Vec<u8>::from(g(")")?)?')]
    assert lent_unwraps('let v = make(1)?;\nsize(&v);\nok(&make(1));\n') == []
    assert lent_unwraps('if a &&f(x)? {}\n// size(&make(1)?)\nsay("&make(1)?");\n') == []


def test_the_check_sees_each_temporary_by_as():
    # Each of these leaked under LeakSanitizer with Vx 8b955de6e, and none with 41cb269.
    assert temporaries_by_as('if is_word(p, 0, n, &lit("close" as *const u8, 5)) {\n') == [
        (1, '&lit("close" as *const u8, 5)')]
    assert temporaries_by_as('return size(&make(n as i32));\n') == [(1, '&make(n as i32)')]
    assert temporaries_by_as('return size(&make(8)) as i64;\n') == [(1, '&make(8)')]
    assert temporaries_by_as('return lit("abc" as *const u8, 3).len();\n') == [(1, 'lit("abc" as *const u8, 3)')]
    assert temporaries_by_as('return size(&wrap(lit("abc" as *const u8,\n  3)));\n') == [
        (1, '&wrap(lit("abc" as *const u8, 3))')]
    # And none of these did.
    assert temporaries_by_as('return size(&lit("abc", 3));\nreturn take(lit("abc" as *const u8, 3));\n') == []
    assert temporaries_by_as('let v = lit("abc" as *const u8, 3);\nreturn size(&v) + n as i32;\n') == []
    assert temporaries_by_as('return size2(&wrap(make()), "abc" as *const u8);\n// &f(x as i32)\n') == []


def test_the_check_sees_each_temporary_after_an_index_borrow():
    # Each of these leaked under LeakSanitizer with Vx 8b955de6e and with 41cb269.
    assert temporaries_after_index_borrows('if !same(&options[i].key, &lit("include_usage", 13)) {\n') == [
        (1, '&lit("include_usage", 13)')]
    assert temporaries_after_index_borrows('return eq(&vs[0], &make(13));\n') == [(1, '&make(13)')]
    assert temporaries_after_index_borrows('f(&a[i], Result<i32, i32>::Ok(1), &g(\n  x));\n') == [(1, '&g( x)')]
    # And none of these did.
    assert temporaries_after_index_borrows('return eq(&m.key, &lit("abc", 3));\nreturn eq(&lit("abc", 3), &ms[0].key);\n'
                                           'let w = lit("abc", 3);\nreturn eq(&ms[0].key, &w);\n') == []


def test_no_vx_source_lends_an_unwrapped_value():
    files, found = 0, []
    for path in vx_files():
        files += 1
        found += [f'{path.relative_to(ROOT)}:{line}: {text}' for line, text in lent_unwraps(path.read_text())]
    assert files > 200
    assert not found, ('these lend the value of f()?, which Vx before 0f2d71c31 can leak (Vx#4814); bind it to a name '
                       'first:\n' + '\n'.join(found))


def test_no_vx_source_borrows_a_temporary_that_an_as_is_in_or_around():
    found = []
    for path in vx_files():
        found += [f'{path.relative_to(ROOT)}:{line}: {text}' for line, text in temporaries_by_as(path.read_text())]
    assert not found, ('Vx before 599cfd035, such as 8b955de6e, never drops these temporaries (Vx#4591): pass a '
                       'string literal with no `as`, or bind the value to a name first:\n' + '\n'.join(found))


def test_no_vx_source_borrows_a_temporary_after_an_index_borrow():
    found = []
    for path in vx_files():
        found += [f'{path.relative_to(ROOT)}:{line}: {text}'
                  for line, text in temporaries_after_index_borrows(path.read_text())]
    assert not found, ('Vx before 0f2d71c31, such as 8b955de6e, never drops these temporaries, which follow an '
                       'argument that borrows through an index; bind each to a name first:\n' + '\n'.join(found))
