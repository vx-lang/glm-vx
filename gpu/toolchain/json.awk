# JSON for the build's awk programs (gpu/spawn/spawn.awk, gpu/toolchain/adapt_ir.awk), in POSIX awk: gawk,
# mawk and busybox awk run it. `awk -f gpu/toolchain/json.awk -f PROGRAM.awk ...`.
#
# json_parse(text) reads a JSON document and fills, for the value at each PATH ("" the document,
# "kernels.0.params.2.name" a member of an element of ...; keys must not hold a "."):
#   JT[PATH]     its type: o object, a array, s string, n number, t true, f false, z null
#   JV[PATH]     a string's text (escapes undone; \u only below 128), a number's spelling
#   JN[PATH]     an object's or an array's number of members
#   JK[PATH, i]  an object's i-th key (from 0), in the document's order
# It returns 1, or 0 with JERR saying what is wrong.
#
# json_dump(PATH, INDENT) writes that value back as Python's json.dumps(indent=2) does at depth INDENT
# (a string of spaces): keys in the document's order, ", " and ": " separators.
# json_str(S) is S as a JSON string, escaped as json.dumps escapes ASCII.

function json_parse(text) {
  JTEXT = text; JPOS = 1; JLEN = length(text); JERR = ""
  if (!json_value("")) return 0
  json_ws()
  if (JPOS <= JLEN) return json_fail("text after the document")
  return 1
}

function json_fail(what) {
  if (JERR == "") JERR = what " at character " JPOS
  return 0
}

function json_ws(  c) {
  while (JPOS <= JLEN) {
    c = substr(JTEXT, JPOS, 1)
    if (c != " " && c != "\t" && c != "\n" && c != "\r") break
    JPOS++
  }
}

function json_child(path, key) {
  return path == "" ? key : path "." key
}

function json_value(path,   c, n, key) {
  json_ws()
  c = substr(JTEXT, JPOS, 1)
  if (c == "{") {
    JT[path] = "o"; JPOS++; n = 0; json_ws()
    if (substr(JTEXT, JPOS, 1) == "}") JPOS++
    else while (1) {
      json_ws()
      if (substr(JTEXT, JPOS, 1) != "\"" || !json_string()) return json_fail("expected a key")
      key = JSTR; JK[path, n] = key; n++
      json_ws()
      if (substr(JTEXT, JPOS, 1) != ":") return json_fail("expected :")
      JPOS++
      if (!json_value(json_child(path, key))) return 0
      json_ws(); c = substr(JTEXT, JPOS, 1); JPOS++
      if (c == "}") break
      if (c != ",") return json_fail("expected , or }")
    }
    JN[path] = n
  } else if (c == "[") {
    JT[path] = "a"; JPOS++; n = 0; json_ws()
    if (substr(JTEXT, JPOS, 1) == "]") JPOS++
    else while (1) {
      if (!json_value(json_child(path, n))) return 0
      n++
      json_ws(); c = substr(JTEXT, JPOS, 1); JPOS++
      if (c == "]") break
      if (c != ",") return json_fail("expected , or ]")
    }
    JN[path] = n
  } else if (c == "\"") {
    if (!json_string()) return 0
    JT[path] = "s"; JV[path] = JSTR
  } else if (match(substr(JTEXT, JPOS, 64), /^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?/)) {
    JT[path] = "n"; JV[path] = substr(JTEXT, JPOS, RLENGTH); JPOS += RLENGTH
  } else if (substr(JTEXT, JPOS, 4) == "true") {
    JT[path] = "t"; JV[path] = "true"; JPOS += 4
  } else if (substr(JTEXT, JPOS, 5) == "false") {
    JT[path] = "f"; JV[path] = "false"; JPOS += 5
  } else if (substr(JTEXT, JPOS, 4) == "null") {
    JT[path] = "z"; JV[path] = "null"; JPOS += 4
  } else return json_fail("expected a value")
  return 1
}

# The string at JPOS (its opening quote) into JSTR; JPOS after its closing quote.
function json_string(   out, c, e, code) {
  out = ""; JPOS++
  while (JPOS <= JLEN) {
    if (match(substr(JTEXT, JPOS, 4096), /^[^"\\]+/)) {
      out = out substr(JTEXT, JPOS, RLENGTH); JPOS += RLENGTH
      continue
    }
    c = substr(JTEXT, JPOS, 1); JPOS++
    if (c == "\"") { JSTR = out; return 1 }
    e = substr(JTEXT, JPOS, 1); JPOS++
    if (e == "\"" || e == "\\" || e == "/") out = out e
    else if (e == "n") out = out "\n"
    else if (e == "t") out = out "\t"
    else if (e == "r") out = out "\r"
    else if (e == "b") out = out "\b"
    else if (e == "f") out = out "\f"
    else if (e == "u") {
      code = json_hex(substr(JTEXT, JPOS, 4)); JPOS += 4
      if (code < 1 || code > 127) return json_fail("a \\u escape outside ASCII")
      out = out sprintf("%c", code)
    } else return json_fail("a bad escape")
  }
  return json_fail("an unterminated string")
}

function json_hex(s,   i, d, v) {
  v = 0
  for (i = 1; i <= length(s); i++) {
    d = index("0123456789abcdef", tolower(substr(s, i, 1)))
    if (!d) return -1
    v = v * 16 + d - 1
  }
  return length(s) == 4 ? v : -1
}

function json_str(s,   out, i, c) {
  out = ""
  for (i = 1; i <= length(s); i++) {
    c = substr(s, i, 1)
    if (c == "\"" || c == "\\") out = out "\\" c
    else if (c == "\n") out = out "\\n"
    else if (c == "\t") out = out "\\t"
    else if (c == "\r") out = out "\\r"
    else if (c == "\b") out = out "\\b"
    else if (c == "\f") out = out "\\f"
    else if (json_ord(c)) out = out sprintf("\\u%04x", json_ord(c))
    else out = out c
  }
  return "\"" out "\""
}

function json_ord(c,   i) {
  for (i = 1; i < 32; i++) if (sprintf("%c", i) == c) return i
  return 0
}

function json_dump(path, indent,   t, i, n, out, inner, key) {
  t = JT[path]
  if (t == "s") return json_str(JV[path])
  if (t != "o" && t != "a") return JV[path]
  n = JN[path]
  if (n == 0) return t == "o" ? "{}" : "[]"
  inner = indent "  "
  out = t == "o" ? "{" : "["
  for (i = 0; i < n; i++) {
    out = out (i ? "," : "") "\n" inner
    if (t == "o") {
      key = JK[path, i]
      out = out json_str(key) ": " json_dump(json_child(path, key), inner)
    } else out = out json_dump(json_child(path, i), inner)
  }
  return out "\n" indent (t == "o" ? "}" : "]")
}

# The whole of a file, as one string (each line with its newline).
function read_all(file,   line, text, rc) {
  text = ""
  while ((rc = (getline line < file)) > 0) text = text line "\n"
  if (rc < 0) return ""
  close(file)
  return text
}
