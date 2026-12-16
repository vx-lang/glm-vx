# The checks and text work of gpu/spawn/build_kernel.sh, in POSIX awk (gawk, mawk, busybox):
#   awk -f gpu/toolchain/json.awk -f gpu/spawn/spawn.awk -v MODE=... [-v NAME=VALUE ...] FILE...
# Each mode reads its files itself and exits: 0 done, 1 with `error: ...` on standard error.
#
#   directives SOURCE [VARIANT]  the source's `// spawn-...` comments, one a line: `include FILE`, `flag -fX`,
#                                `maxnreg N`, and for VARIANT its `vinclude FILE` and `vmachine FILE`
#   rename SOURCE SUFFIX         the source with its `pub [extern] fn glm_vx_spawn_...(` entry renamed <entry>SUFFIX
#   chip MACHINE                 the `chip:` of the machine file's topology (Vx #1982), or nothing
#   target PTX_ARCH [REQ VARIANT]  the GPU ptxas assembles for (ptxas_target below)
#   params MANIFEST              vxc's parameter list in our form (JSON), without the PTX's alignments
#   check MANIFEST PTX ARCH      vxc's manifest checked against its PTX; prints `entry NAME`, `params N` and
#                                `names A B ...` (the parameters but the arrival count)
#   json MANIFEST PTX ARCH ...   our manifest (glm-vx-spawn-v2), from the same check (the -v values below)
#   version PTX                  the PTX's .version
#   raise PTX VERSION            the PTX with its .version raised to VERSION
#   maxnreg PTX ENTRY N          the PTX with `.maxnreg N` after ENTRY's parameter list
#   extern SOURCE ENTRY NAMES    `pub extern fn ENTRY` takes exactly NAMES (space-separated), as --library needs
#   same A B                     A and B hold the same kernel apart from its entry name and label numbers
#   ptxas_summary MANIFEST       registers, stack, spills and shared memory from the manifest's ptxas_log;
#                                fails if the kernel has a stack frame or spills
#
# vxc --emit-ptx writes the PTX of the one `spawn on(Topology::Device)` region of a source and a manifest of its
# parameters: the function's, in declared order (Vx docs/lang/abi.md section 3.5). A scalar is passed by value; a
# tensor of rank r is a memref descriptor of 3 + 2r u64 (base pointer, aligned pointer, offset, sizes, strides).

BEGIN {
  SCALAR["i32"] = ".u32"; SCALAR["i64"] = ".u64"; SCALAR["f32"] = ".f32"
  split("f32 32 i32 32 i64 64 u64 64 u32 32 u16 16 u8 8 bf16 16 f16 16 f8e4m3 8", e, " ")
  for (i = 1; i < 20; i += 2) BITS[e[i]] = e[i + 1]
  WS = "[ \t\r\n\f\v]"
  if (MODE == "directives") directives(ARGV[1], VARIANT)
  else if (MODE == "rename") rename(ARGV[1], SUFFIX)
  else if (MODE == "chip") chip(ARGV[1])
  else if (MODE == "target") print ptxas_target(PTX_ARCH, REQ, VARIANT)
  else if (MODE == "params") { read_manifest(ARGV[1]); kernel_params("kernels.0.params"); print params_json("") }
  else if (MODE == "check") { check(ARGV[1], ARGV[2], ARCH); report() }
  else if (MODE == "json") { check(ARGV[1], ARGV[2], ARCH); manifest() }
  else if (MODE == "version") print ptx_version(ARGV[1])
  else if (MODE == "raise") raise(ARGV[1], VERSION)
  else if (MODE == "maxnreg") set_maxnreg(ARGV[1], ENTRY, N)
  else if (MODE == "extern") extern_names(ARGV[1], ENTRY, NAMES)
  else if (MODE == "same") exit !same_kernel(ARGV[1], ARGV[2])
  else if (MODE == "ptxas_summary") ptxas_summary(ARGV[1])
  else fail("spawn.awk: unknown MODE " MODE)
  exit 0
}

function fail(msg) {
  printf "error: %s\n", msg > "/dev/stderr"
  exit 1
}

function trim(s) {
  sub("^" WS "+", "", s); sub(WS "+$", "", s)
  return s
}

# Lines of a file into LINE[1..n]; returns n. Fails on a file that cannot be read.
function lines(file, LINE,   n, line, rc) {
  n = 0
  while ((rc = (getline line < file)) > 0) LINE[++n] = line
  if (rc < 0) fail("cannot read " file)
  close(file)
  return n
}

function is_word(c) {
  return c ~ /^[A-Za-z0-9_]$/
}

# `// spawn-include: FILE` pastes FILE (relative to the source's folder) in front: shared device helpers.
# `// spawn-vxc: -fFEATURE`: a vxc feature flag for this kernel only. `// spawn-maxnreg: N`: `.maxnreg N` on the
# entry, a register budget for ptxas (glm-vx #38). `// spawn-variant: SUFFIX INCLUDE [MACHINE]`: one build of the
# source per line (--variant SUFFIX), with INCLUDE pasted after the spawn-includes, the entry renamed
# <entry>SUFFIX (`-`: no suffix), and MACHINE (relative to the source) in place of --machine.
function directives(file, variant,   L, n, i, s, f, k, found) {
  n = lines(file, L)
  found = 0
  for (i = 1; i <= n; i++) {
    s = L[i]
    if (s !~ "^//" WS "*spawn-") continue
    sub("^//" WS "*", "", s)
    if (s ~ "^spawn-include:" WS "*[^ \t\r\n\f\v]+" WS "*$") {
      sub("^spawn-include:" WS "*", "", s); print "include " trim(s)
    } else if (s ~ "^spawn-vxc:" WS "*-f[A-Za-z0-9_-]+" WS "*$") {
      sub("^spawn-vxc:" WS "*", "", s); print "flag " trim(s)
    } else if (s ~ "^spawn-maxnreg:" WS "*[0-9]+") {
      sub("^spawn-maxnreg:" WS "*", "", s); match(s, /^[0-9]+/)
      if (!is_word(substr(s, RLENGTH + 1, 1))) print "maxnreg " substr(s, 1, RLENGTH)
    } else if (variant != "" && !found && s ~ "^spawn-variant:" WS "*[^ \t\r\n\f\v]+" WS "+[^ \t\r\n\f\v]+(" WS "+[^ \t\r\n\f\v]+)?" WS "*$") {
      sub("^spawn-variant:" WS "*", "", s)
      k = split(trim(s), f, WS "+")
      if (f[1] == variant) {
        found = 1
        print "vinclude " f[2]
        if (k == 3) print "vmachine " f[3]
      }
    }
  }
  if (variant != "" && !found) fail("no `// spawn-variant: " variant " ...` line in the source")
}

# The source with its first `pub fn glm_vx_spawn_X(` or `pub extern fn glm_vx_spawn_X(` renamed X<suffix>.
function rename(file, suffix,   L, n, i, done, s, at, head, tail, j) {
  n = lines(file, L)
  done = suffix == "-"
  for (i = 1; i <= n; i++) {
    if (!done && match(L[i], /pub (extern )?fn glm_vx_spawn_[A-Za-z0-9_]+\(/) && (RSTART == 1 || !is_word(substr(L[i], RSTART - 1, 1)))) {
      at = RSTART + RLENGTH - 1  # the "("
      L[i] = substr(L[i], 1, at - 1) suffix substr(L[i], at)
      done = 1
    }
  }
  if (!done) fail("no `pub extern fn glm_vx_spawn_...(` entry to rename")
  for (i = 1; i <= n; i++) print L[i]
}

function chip(file,   L, n, i, s) {
  n = lines(file, L)
  for (i = 1; i <= n; i++) {
    s = L[i]
    if (s ~ "^" WS "*chip:" WS "*sm_[A-Za-z0-9_]") {
      sub("^" WS "*chip:" WS "*", "", s); match(s, /^sm_[A-Za-z0-9_]+/)
      print substr(s, 1, RLENGTH)
      return
    }
  }
}

function sm(arch) {
  return arch ~ /^sm_[0-9]+a?$/ ? substr(arch, 4) + 0 : -1
}

# The GPU ptxas assembles for: the real device, which may be newer than the PTX target (an H100 runs sm_80 PTX
# through the driver JIT, so ptxas checks it for sm_90), never older. Arch-specific PTX (sm_90a: wgmma,
# setmaxnreg) runs only on that exact chip. A variant newer than the device (sm_90 on an A100 pod) is checked
# for itself.
function ptxas_target(ptx_arch, requested, variant,   target) {
  if (variant != "" && requested != "") {
    if (sm(requested) < 0) fail("arch must look like sm_90; got '" requested "' / '" requested "'")
    if (sm(requested) < sm(ptx_arch)) requested = ptx_arch
  }
  target = requested != "" ? requested : ptx_arch
  if (sm(target) < 0 || sm(ptx_arch) < 0) fail("arch must look like sm_90; got '" target "' / '" ptx_arch "'")
  if (sm(target) < sm(ptx_arch)) fail("ptxas arch " target " is older than the PTX target " ptx_arch)
  if (ptx_arch ~ /a$/ && target != ptx_arch) fail(ptx_arch " PTX assembles only for " ptx_arch ", not " target)
  return target
}

function pylist(A, n,   i, s) {  # A[1..n] as Python prints a list of strings
  s = "["
  for (i = 1; i <= n; i++) s = s (i > 1 ? ", " : "") "'" A[i] "'"
  return s "]"
}

function sorted_keys(SET, OUT,   n, k, i, j, t) {  # SET's keys sorted into OUT[1..n]
  n = 0
  for (k in SET) OUT[++n] = k
  for (i = 2; i <= n; i++) for (j = i; j > 1 && (OUT[j - 1] "") > (OUT[j] ""); j--) { t = OUT[j]; OUT[j] = OUT[j - 1]; OUT[j - 1] = t }
  return n
}

function sorted_numbers(SET, OUT,   n, k, i, j, t) {
  n = 0
  for (k in SET) OUT[++n] = k + 0
  for (i = 2; i <= n; i++) for (j = i; j > 1 && OUT[j - 1] > OUT[j]; j--) { t = OUT[j]; OUT[j] = OUT[j - 1]; OUT[j - 1] = t }
  return n
}

# vxc's parameter list in our form, into P_* [0..NP-1]. vxc's `element` is the MLIR type (u16 is i16), so the
# element comes from the Vx type, `&Tensor<u16, [?], Memory::HBM>`. A kernel with code after a group of blocks
# (Vx #2187) takes the groups' arrival counts last, as `arrivals` (Vx #2188): `elements` u32s, zeroed before the
# first launch, which each group's last pass zeroes again.
function kernel_params(base,   n, i, p, kind, t, element, rank, words) {
  n = JN[base]
  for (i = 0; i < n; i++) {
    p = base "." i
    kind = JV[p ".kind"]
    P_NAME[i] = JV[p ".name"]; P_PATH[i] = p
    if (kind == "arrivals") {
      if (i != n - 1 || JV[p ".element"] != "i32" || JV[p ".rank"] != 1 || JV[p ".words"] != 5 \
          || !(p ".zero_before_first_launch" in JT) || JT[p ".zero_before_first_launch"] == "f" \
          || JT[p ".zero_before_first_launch"] == "z")
        fail("unsupported arrivals parameter " json_dump(p, ""))
      P_KIND[i] = "arrivals"; P_ELEMENT[i] = "i32"; P_RANK[i] = 1
      continue
    }
    if (kind == "scalar") {
      t = JV[p ".type"]
      if (!(t in SCALAR) || JV[p ".words"] != 1) fail("unsupported scalar parameter " json_dump(p, ""))
      P_KIND[i] = "scalar"; P_TYPE[i] = t
    } else if (kind == "tensor") {
      # A `Distinct` or `DisjointRanges` tensor is its tensor at run time.
      t = JV[p ".type"]; element = ""
      if (match(t, /^&(mut )?((Distinct|DisjointRanges)<)?Tensor<[A-Za-z0-9_]+,/)) {
        element = substr(t, 1, RLENGTH - 1); sub(/.*Tensor</, "", element)
      }
      rank = JV[p ".rank"]; words = JV[p ".words"]
      if (!(element in BITS) || (rank != 1 && rank != 2 && rank != 3 && rank != 4) || words != 3 + 2 * rank)
        fail("unsupported tensor parameter " json_dump(p, ""))
      if ((JT[p ".mutable"] == "t") != (substr(t, 1, 5) == "&mut "))
        fail("manifest mutable flag disagrees with the type: " json_dump(p, ""))
      P_KIND[i] = "memref"; P_ELEMENT[i] = element; P_RANK[i] = rank; P_MUT[i] = JT[p ".mutable"] == "t"
    } else fail("unknown parameter kind " json_dump(p, ""))
  }
  NP = n
}

function read_manifest(file,   text) {
  text = read_all(file)
  if (text == "") fail("cannot read " file)
  if (!json_parse(text)) fail(file ": " JERR)
}

function check(manifest_file, ptx_file, arch,   k, names, i) {
  read_manifest(manifest_file)
  k = JN["kernels"]
  if (k == 0) fail("vxc wrote no GPU kernel; a region outside the device allow-list runs on the host (Vx #1945)")
  if (k > 1) {
    for (i = 0; i < k; i++) names[i + 1] = JV["kernels." i ".name"]
    fail("expected one GPU kernel per file, got " pylist(names, k))
  }
  ENTRY_NAME = JV["kernels.0.name"]
  NPTX = lines(ptx_file, PTX)
  if (JV["target"] != arch || !has_target(arch)) fail("PTX is not for " arch)
  kernel_params("kernels.0.params")
  check_params(ENTRY_NAME)
  DYNAMIC = check_dynamic_shared()
  WAITS = JT["kernels.0.waits_for_earlier_kernels"] == "t"
  if (WAITS && !ptx_has("griddepcontrol.wait"))
    fail("the vxc manifest says the kernel waits for earlier kernels, but its PTX has no griddepcontrol.wait")
}

function has_target(arch,   i, c) {
  for (i = 1; i <= NPTX; i++)
    if (index(PTX[i], ".target " arch) == 1) {
      c = substr(PTX[i], length(".target " arch) + 1, 1)
      if (!is_word(c)) return 1
    }
  return 0
}

function ptx_has(s,   i) {
  for (i = 1; i <= NPTX; i++) if (index(PTX[i], s)) return 1
  return 0
}

function report(   i, s) {
  print "entry " ENTRY_NAME
  print "params " NP
  s = ""
  for (i = 0; i < NP; i++) if (P_KIND[i] != "arrivals") s = s (s == "" ? "" : " ") P_NAME[i]
  print "names " s
}

# The manifest's dynamic_shared_bytes (Vx #1984, PR #1995) agrees with the PTX: an `.extern .shared` array
# exactly when it is positive, since a launch passes that size.
function check_dynamic_shared(   p, nbytes, extern, i) {
  p = "kernels.0.dynamic_shared_bytes"
  nbytes = (p in JT) ? JV[p] : "0"
  if ((p in JT) && (JT[p] != "n" || nbytes !~ /^[0-9]+$/))
    fail("manifest dynamic_shared_bytes must be a nonnegative integer, got " json_dump(p, ""))
  extern = 0
  for (i = 1; i <= NPTX; i++) if (PTX[i] ~ "^" WS "*\\.extern \\.shared([^A-Za-z0-9_]|$)") extern = 1
  if (extern != (nbytes + 0 > 0))
    fail("the manifest says " nbytes " dynamic shared bytes, but the PTX " (extern ? "declares" : "has no") " .extern .shared memory")
  return nbytes
}

# The PTX's parameters are the manifest's, and its loads and stores agree with the manifest's tensors: exactly
# the mutable tensors are stored to, and each tensor is loaded at its element width.
function check_params(entry,   text, i, at, rest, close_at, head, body, np, part, s, t, ptr, align, got, expected,
                      words, j, slot, owner_first, nb, B, reg, base, a, stored, atomic, declared, widths, w, allowed,
                      bad, S1, S2, S3, ns, n1, n2, n3, ADDR, W, msg) {
  text = ""
  for (i = 1; i <= NPTX; i++) text = text PTX[i] "\n"
  at = index(text, ".entry " entry "(")
  if (!at) fail("no .entry " entry " in PTX")
  rest = substr(text, at + length(".entry " entry "("))
  close_at = index(rest, ")")
  if (!close_at) fail("no .entry " entry " in PTX")
  head = substr(rest, 1, close_at - 1)
  body = substr(rest, close_at + 1)
  # The PTX's parameter words: (type with .b read as .u, whether a .ptr), and a pointer's .align.
  np = split(head, part, ",")
  got = ""
  for (i = 1; i <= np; i++) {
    s = part[i]; sub("^" WS "+", "", s)
    if (!match(s, "^\\.param" WS "+\\.[A-Za-z0-9_]+")) fail("PTX parameter " (i - 1) " is not a .param: " trim(part[i]))
    t = substr(s, 1, RLENGTH); sub("^\\.param" WS "+", "", t)
    s = substr(s, RLENGTH + 1)
    gsub(/\.b/, ".u", t)
    ptr = 0; align = 1
    if (match(s, "^" WS "+\\.ptr")) {
      ptr = 1; s = substr(s, RLENGTH + 1)
      if (match(s, "^" WS "+\\.align" WS "+[0-9]+")) { s = substr(s, 1, RLENGTH); sub(/.*[^0-9]/, "", s); align = s + 0 }
    }
    ALIGN[i - 1] = align
    got = got (i > 1 ? ", " : "") "('" t "', " (ptr ? "True" : "False") ")"
  }
  expected = ""; nb = 0
  for (j = 0; j < NP; j++) {
    if (P_KIND[j] == "scalar") {
      expected = expected (nb ? ", " : "") "('" SCALAR[P_TYPE[j]] "', False)"; nb++
    } else {
      FIRST[j] = nb
      words = 3 + 2 * P_RANK[j]
      for (i = 0; i < words; i++) {
        expected = expected (nb ? ", " : "") "('.u64', " (i < 2 ? "True" : "False") ")"; nb++
      }
    }
  }
  if (got != expected) fail("PTX parameters [" got "] do not match the vxc manifest [" expected "]")

  # The body's instructions, a line each: parameter loads, cvta, the 64-bit address arithmetic, and the stores,
  # atomics and loads through a %rd register.
  nb = split(body, B, "\n")
  for (i = 1; i <= nb; i++) {
    s = B[i]
    if (match(s, "ld\\.param\\.b64" WS "+%rd[0-9]+, \\[[A-Za-z0-9_$]+\\];")) {
      t = substr(s, RSTART, RLENGTH); sub("^ld\\.param\\.b64" WS "+", "", t)
      reg = t; sub(/,.*/, "", reg); sub(/^[^[]*\[/, "", t); sub(/\];$/, "", t)
      if (!(t in PARAM_REG)) PARAM_REG[t] = reg
    }
    if (match(s, "cvta\\.to\\.global\\.u64" WS "+%rd[0-9]+, %rd[0-9]+;")) {
      t = substr(s, RSTART, RLENGTH); sub("^cvta\\.to\\.global\\.u64" WS "+", "", t)
      reg = t; sub(/,.*/, "", reg); sub(/^.*, /, "", t); sub(/;$/, "", t)
      if (!(t in GLOBAL_REG)) GLOBAL_REG[t] = reg
    }
    # Registers computed from an address by 64-bit address arithmetic (add/sub/mov/cvta); mad.lo a, b, c, base:
    # only the addend is an address (a row base plus row * stride).
    if (match(s, "^" WS "*(add|sub|mov|cvta)[.A-Za-z0-9_]*" WS "+%rd[0-9]+,[^;]*;")) {
      t = substr(s, RSTART, RLENGTH); sub("^" WS "*[^ \t\r\n\f\v]+" WS "+", "", t)
      reg = t; sub(/,.*/, "", reg); sub(/^[^,]*,/, "", t)
      while (match(t, /%rd[0-9]+/)) { edge(substr(t, RSTART, RLENGTH), reg); t = substr(t, RSTART + RLENGTH) }
    }
    if (match(s, "^" WS "*mad\\.lo\\.[su]64" WS "+%rd[0-9]+,[^;]*," WS "*%rd[0-9]+;")) {
      t = substr(s, RSTART, RLENGTH); sub("^" WS "*mad\\.lo\\.[su]64" WS "+", "", t)
      reg = t; sub(/,.*/, "", reg); sub(/;$/, "", t); sub(/.*,/, "", t); t = trim(t)
      edge(t, reg)
    }
    if (match(s, "st\\.global(\\.v[24])?\\.[A-Za-z0-9_]+" WS "+\\[%rd[0-9]+([+-][0-9]+)?\\]")) STORE[address(s)] = 1
    if (match(s, "(atom|red)\\.global(\\.[A-Za-z0-9_]+)+" WS "+(%[A-Za-z0-9_]+," WS "*)?\\[%rd[0-9]+([+-][0-9]+)?\\]")) STORE[address(s)] = 1
    if (match(s, "st\\.(relaxed|release)\\.(sys|gpu|cta)\\.global(\\.v[24])?\\.[A-Za-z0-9_]+" WS "+\\[%rd[0-9]+([+-][0-9]+)?\\]"))
      ATOMIC[address(s)] = 1
    if (match(s, "ld\\.global(\\.nc)?(\\.v[24])?\\.[bsuf][0-9]+" WS "+(%[A-Za-z0-9_]+|\\{[^}]*\\}), \\[%rd[0-9]+([+-][0-9]+)?\\]")) {
      t = substr(s, RSTART, RLENGTH); w = t; sub(WS ".*", "", w); sub(/.*\.[bsuf]/, "", w)
      LOADW[address(s), w] = 1
    }
  }

  for (j = 0; j < NP; j++) {
    if (P_KIND[j] != "memref") continue
    # The aligned pointer (second descriptor word) is the one the kernel dereferences. The machine file's HBM
    # alignment (Vx #2375): a `&` tensor's pointer is `.align 16`, so LLVM may load four words at once.
    slot = FIRST[j] + 1
    P_ALIGN[j] = ALIGN[slot]
    if (P_MUT[j]) declared[P_NAME[j]] = 1
    if (!((entry "_param_" slot) in PARAM_REG)) {
      if (P_MUT[j]) fail("mut tensor " P_NAME[j] " is never loaded")
      continue
    }
    reg = PARAM_REG[entry "_param_" slot]
    base = (reg in GLOBAL_REG) ? GLOBAL_REG[reg] : reg
    split("", ADDR); reach(base, ADDR)
    split("", W)
    for (a in ADDR) {
      if (a in STORE) stored[P_NAME[j]] = 1
      if (a in ATOMIC) atomic[P_NAME[j]] = 1
      for (w = 8; w <= 128; w *= 2) if ((a, w) in LOADW) W[w] = 1
    }
    # vxc may load an i64 as two 32-bit halves, bf16 and f16 as words of two and f8e4m3 as words of four
    # (ld.global.nc.v4.b32: 16 bytes of a lane matmul's tile, Vx #3696).
    allowed = BITS[P_ELEMENT[j]]
    bad = 0
    for (w in W) if (w + 0 != allowed && !(w == 32 && (P_ELEMENT[j] == "i64" || P_ELEMENT[j] == "bf16" || P_ELEMENT[j] == "f16" || P_ELEMENT[j] == "f8e4m3"))) bad = 1
    if (bad) {
      n1 = sorted_numbers(W, S1); msg = ""
      for (i = 1; i <= n1; i++) msg = msg (i > 1 ? ", " : "") S1[i]
      fail(P_NAME[j] " is " P_ELEMENT[j] " in the manifest but loaded [" msg "] bits wide")
    }
  }
  # An atomic read-modify-write (core::sync::atomic) changes the tensor as a store does. An atomic store
  # (st.relaxed.sys.global, st.release.sys.global) may go to a `&` tensor (topk_select_*'s out_ids) or a `&mut`
  # one (tp_all_reduce's buffers): it satisfies a mut tensor, it does not demand one.
  bad = 0
  for (s in stored) if (!(s in declared)) bad = 1
  for (s in declared) if (!(s in stored) && !(s in atomic)) bad = 1
  if (bad) {
    n1 = sorted_keys(stored, S1); n2 = sorted_keys(atomic, S2); n3 = sorted_keys(declared, S3)
    fail("kernel stores to " pylist(S1, n1) " (atomically to " pylist(S2, n2) ") but the manifest marks " pylist(S3, n3) " mut")
  }
}

function edge(from, to) {
  NEXT[from] = NEXT[from] " " to
}

# Every register reached from base through NEXT, base included.
function reach(base, SEEN,   todo, n, r, k, D, nd) {
  SEEN[base] = 1; todo[n = 1] = base
  while (n > 0) {
    r = todo[n--]
    nd = split(NEXT[r], D, " ")
    for (k = 1; k <= nd; k++) if (!(D[k] in SEEN)) { SEEN[D[k]] = 1; todo[++n] = D[k] }
  }
}

# The %rd register of the address in the text RSTART/RLENGTH matched in s.
function address(s,   t) {
  t = substr(s, RSTART, RLENGTH)
  sub(/.*\[/, "", t); sub(/[]+-].*/, "", t)
  return t
}

function q(s) {
  return json_str(s)
}

function tf(x) {
  return x ? "true" : "false"
}

# Our parameter list as JSON at depth INDENT (the manifest's "params"). A memref's align comes from the PTX
# (check_params), so `params` mode leaves it out.
function params_json(indent,   o, j, in1, in2) {
  if (NP == 0) return "[]"
  in1 = indent "  "; in2 = in1 "  "
  o = "["
  for (j = 0; j < NP; j++) {
    o = o (j ? "," : "") "\n" in1 "{\n" in2 "\"name\": " q(P_NAME[j]) ",\n" in2 "\"kind\": " q(P_KIND[j]) ",\n"
    if (P_KIND[j] == "scalar") o = o in2 "\"type\": " q(P_TYPE[j])
    else if (P_KIND[j] == "arrivals")
      o = o in2 "\"element\": \"i32\",\n" in2 "\"rank\": 1,\n" in2 "\"elements\": " json_dump(P_PATH[j] ".elements", in2)
    else {
      o = o in2 "\"element\": " q(P_ELEMENT[j]) ",\n" in2 "\"rank\": " P_RANK[j] ",\n" in2 "\"mut\": " tf(P_MUT[j])
      if (j in P_ALIGN) o = o ",\n" in2 "\"align\": " P_ALIGN[j]
    }
    o = o "\n" in1 "}"
  }
  return o "\n" indent "]"
}

# Our manifest, laid out as Python's json.dumps(indent=2) lays it out (gpu/spawn/build.py wrote it until
# 2026-12-16). The -v values: FLAGS (vxc's -f flags, space-
# separated), MAXNREG, SOURCE_SHA, PTX_SHA, VXC_VERSION; with --ptx-version RAISED_FROM, RAISED_TO, VXC_PTX_SHA;
# with ptxas PTXAS_ARCH and PTXAS_LOG (a file); with --library LIBRARY, LIBRARY_SHA, DISPATCH.
function manifest(   j, o, p, nf, F, i, nl, LOG, logtext) {
  o = "{\n  \"schema\": \"glm-vx-spawn-v2\",\n  \"entry\": " q(ENTRY_NAME) ",\n  \"params\": " params_json("  ")
  o = o ",\n  \"vx_params\": " json_dump("kernels.0.params", "  ")
  o = o ",\n  \"launch\": " (("kernels.0.launch" in JT) ? json_dump("kernels.0.launch", "  ") : "null")
  o = o ",\n  \"dynamic_shared_bytes\": " DYNAMIC ",\n  \"arch\": " q(ARCH) ",\n  \"vxc_flags\": "
  nf = split(FLAGS, F, " ")
  if (nf == 0) o = o "[]"
  else {
    o = o "["
    for (i = 1; i <= nf; i++) o = o (i > 1 ? "," : "") "\n    " q(F[i])
    o = o "\n  ]"
  }
  o = o ",\n  \"maxnreg\": " (MAXNREG == "" ? "null" : MAXNREG + 0)
  o = o ",\n  \"source_sha256\": " q(SOURCE_SHA) ",\n  \"ptx_sha256\": " q(PTX_SHA) ",\n  \"vxc\": " q(VXC_VERSION)
  o = o ",\n  \"assembly_validated\": " tf(PTXAS_ARCH != "") ",\n  \"gpu_execution_validated\": false"
  if (RAISED_TO != "")
    o = o ",\n  \"ptx_version\": {\n    \"vxc\": " q(RAISED_FROM) ",\n    \"raised_to\": " q(RAISED_TO) \
        ",\n    \"vxc_ptx_sha256\": " q(VXC_PTX_SHA) "\n  }"
  if (WAITS) o = o ",\n  \"waits_for_earlier_kernels\": true"
  if (PTXAS_ARCH != "") {
    o = o ",\n  \"ptxas_arch\": " q(PTXAS_ARCH) ",\n  \"ptxas_log\": "
    # The log as Python's str.strip().splitlines() gives it.
    logtext = ""
    nl = lines(PTXAS_LOG, LOG)
    for (i = 1; i <= nl; i++) logtext = logtext (i > 1 ? "\n" : "") LOG[i]
    logtext = trim(logtext)
    nl = logtext == "" ? 0 : split(logtext, LOG, "\n")
    if (nl == 0) o = o "[]"
    else {
      o = o "["
      for (i = 1; i <= nl; i++) o = o (i > 1 ? "," : "") "\n    " q(LOG[i])
      o = o "\n  ]"
    }
  }
  if (LIBRARY != "")
    o = o ",\n  \"library\": " q(LIBRARY) ",\n  \"library_sha256\": " q(LIBRARY_SHA) ",\n  \"dispatch_lib\": " q(DISPATCH)
  print o "\n}"
}

function ptx_version(file,   L, n, i, s) {
  n = lines(file, L)
  for (i = 1; i <= n; i++)
    if (L[i] ~ "^\\.version [0-9]+\\.[0-9]+" WS "*$") { s = L[i]; sub(/^\.version /, "", s); return trim(s) }
  fail("cannot raise the PTX version to " VERSION ": no .version line or a bad version")
}

function version_number(v,   d) {
  split(v, d, ".")
  return d[1] * 10000 + d[2]
}

# PTX with its `.version` raised to VERSION. vxc pins sm_90a to PTX 8.0, and fence.proxy.tensormap::generic (which
# a tensor map in global memory needs, CUDA programming guide 4.12.2.2) needs 8.3; a newer version accepts every
# older instruction, so only the header changes. Never lower it.
function raise(file, version,   L, n, i, old, done) {
  if (version !~ /^[0-9]+\.[0-9]+$/) fail("cannot raise the PTX version to '" version "': no .version line or a bad version")
  old = ptx_version(file)
  if (version_number(version) < version_number(old))
    fail("--ptx-version " version " is older than the " old " vxc wrote")
  n = lines(file, L)
  for (i = 1; i <= n; i++) {
    if (!done && L[i] ~ "^\\.version [0-9]+\\.[0-9]+" WS "*$") { L[i] = ".version " version; done = 1 }
    print L[i]
  }
}

# PTX with `.maxnreg N` on entry, after its parameter list.
function set_maxnreg(file, entry, registers,   L, n, i, start, end) {
  if (registers !~ /^[0-9]+$/ || registers < 16 || registers > 255) fail("spawn-maxnreg " registers " is outside 16..255")
  n = lines(file, L)
  for (i = 1; i <= n; i++) {
    if (L[i] ~ /^\.maxnreg([^A-Za-z0-9_]|$)/) fail("the PTX already has a .maxnreg")
    if (!start && L[i] == ".visible .entry " entry "(") start = i
    else if (start && !end && L[i] == ")") end = i
  }
  if (!start || !end) fail("no parameter list of .entry " entry " in the PTX")
  for (i = 1; i <= n; i++) {
    print L[i]
    if (i == end) print ".maxnreg " registers
  }
}

# The shared library Vx launches from: its `pub extern fn` takes every parameter of the function, so they must be
# exactly the kernel's, in the manifest's order, for the call to line up. Since Vx #3896 a `pub fn` gets no C
# symbol.
function extern_names(file, entry, names,   L, n, i, text, at, rest, depth, c, k, item, got, part, start) {
  n = lines(file, L)
  text = ""
  for (i = 1; i <= n; i++) {
    if (index(L[i], "pub fn " entry "(") == 1) fail("--library needs `pub extern fn " entry "`: since Vx #3896 a `pub fn` gets no C symbol")
    text = text L[i] "\n"
  }
  got = "None"
  at = index(text, "\npub extern fn " entry "(")
  if (index(text, "pub extern fn " entry "(") == 1) at = 0
  else if (at) at++
  else at = -1
  if (at >= 0) {
    rest = substr(text, at + length("pub extern fn " entry "(") + (at == 0 ? 1 : 0))
    if (match(rest, "\\)" WS "*->")) {
      rest = substr(rest, 1, RSTART - 1)
      # Split on commas outside <> and [] (Tensor<f32, [?], Memory::HBM> has commas inside).
      got = ""; k = 0; depth = 0; start = 1
      for (i = 1; i <= length(rest) + 1; i++) {
        c = i <= length(rest) ? substr(rest, i, 1) : ","
        if (c == "<" || c == "[") depth++
        else if (c == ">" || c == "]") depth--
        else if (c == "," && depth == 0) {
          item = trim(substr(rest, start, i - start)); start = i + 1
          if (item == "") continue
          sub(/:.*/, "", item); part[++k] = trim(item)
        }
      }
      got = pylist(part, k)
    }
  }
  n = split(names, L, " ")
  if (got != pylist(L, n)) fail("pub extern fn " entry " takes " got ", but the kernel uses " pylist(L, n))
}

# Two PTX texts hold the same kernel apart from its entry name and label numbering.
function same_kernel(a, b) {
  return normal(read_all(a)) == normal(read_all(b))
}

function normal(ptx,   at, entry, out, i, n, c, rest) {
  at = index(ptx, ".entry")
  if (!at) return "\001" ptx
  ptx = substr(ptx, at)
  if (!match(ptx, /^\.entry [A-Za-z0-9_]+/)) return "\001" ptx
  entry = substr(ptx, 8, RLENGTH - 7)
  out = ""; n = length(entry)
  while ((i = index(ptx, entry)) > 0) {
    c = substr(ptx, i + n, 1)
    if ((i == 1 || !is_word(substr(ptx, i - 1, 1))) && (!is_word(c) || substr(ptx, i + n, 6) == "_param")) {
      out = out substr(ptx, 1, i - 1) "K"
    } else out = out substr(ptx, 1, i + n - 1)
    ptx = substr(ptx, i + n)
  }
  ptx = out ptx
  out = ""
  while (match(ptx, /\$L__BB[0-9]+_/)) {
    out = out substr(ptx, 1, RSTART - 1) "$L__BB_"
    ptx = substr(ptx, RSTART + RLENGTH)
  }
  return out ptx
}

function ptxas_summary(file,   text, logtext, i, regs, stack, ss, sl, t, block) {
  text = read_all(file)
  if (!json_parse(text)) fail(file ": " JERR)
  logtext = ""
  for (i = 0; i < JN["ptxas_log"]; i++) logtext = logtext " " JV["ptxas_log." i]
  if (!match(logtext, /Used [0-9]+ registers/)) fail(file ": no register count in its ptxas_log")
  regs = substr(logtext, RSTART + 5, RLENGTH - 15)
  if (!match(logtext, /[0-9]+ bytes stack frame/)) fail(file ": no stack frame in its ptxas_log")
  stack = substr(logtext, RSTART, RLENGTH); sub(/ .*/, "", stack)
  if (!match(logtext, /[0-9]+ bytes spill stores, [0-9]+ bytes spill loads/)) fail(file ": no spills in its ptxas_log")
  t = substr(logtext, RSTART, RLENGTH); ss = t; sub(/ .*/, "", ss); sl = t; sub(/^.*stores, /, "", sl); sub(/ .*/, "", sl)
  block = ("launch.block" in JT) ? json_dump("launch.block", "") : "None"
  printf "%s: %s registers, %s B stack, %s/%s B spill stores/loads, %s B dynamic shared, block %s\n", JV["entry"], regs,
         stack, ss, sl, ("dynamic_shared_bytes" in JT) ? JV["dynamic_shared_bytes"] : 0, block
  if (stack + 0 || ss + 0 || sl + 0) fail(JV["entry"] ": stack or spills")
}
