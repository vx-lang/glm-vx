# The IR adapter and the PTX checks of gpu/toolchain/build_ptx.sh, in POSIX awk (gawk, mawk, busybox):
#   awk -f gpu/toolchain/json.awk -f gpu/toolchain/adapt_ir.awk -v MODE=adapt -v SHARED=N -v ENTRIES_OUT=FILE IR.ll
#     the LLVM IR of `vxc --emit-llvm` (through mlir-translate) for NVPTX: each glm_vx_gpu_* entry a ptx_kernel,
#     every other function internal, and the device ABI's few externals (ABI.md) defined with NVVM intrinsics;
#     the entries' names go to ENTRIES_OUT, one a line
#   awk ... -v MODE=json -v ENTRIES="A B" -v ARCH=sm_NN ... KERNEL.ptx
#     the PTX checked (its entries, no device calls, hardware indexing) and its record (glm-vx-ptx-v1)
# Exit 0, or 1 with `error: ...` on standard error. No kernel is replaced and there is no CPU fallback: an
# external the ABI does not have fails the build.

BEGIN {
  PREFIX = "glm_vx_gpu_"
  WS = "[ \t\r\n\f\v]"
  # The device ABI: name -> return type and parameter types.
  INDEX_N = split("vx_gpu_thread_idx_x tid.x vx_gpu_block_idx_x ctaid.x vx_gpu_block_dim_x ntid.x vx_gpu_grid_dim_x nctaid.x", IX, " ")
  for (i = 1; i < INDEX_N; i += 2) { RET[IX[i]] = "i32"; ARGS[IX[i]] = "" }
  RET["vx_gpu_shuffle_down_f32"] = "float"; ARGS["vx_gpu_shuffle_down_f32"] = "float, i32"
  RET["vx_gpu_shuffle_idx_f32"] = "float"; ARGS["vx_gpu_shuffle_idx_f32"] = "float, i32"
  RET["abort"] = "void"; ARGS["abort"] = ""
  RET["puts"] = "void"; ARGS["puts"] = "ptr"
  RET["vx_stderr_write"] = "i64"; ARGS["vx_stderr_write"] = "ptr, i64"
  RET["write"] = "i64"; ARGS["write"] = "i32, ptr, i64"
  RET["vx_gpu_barrier"] = "void"; ARGS["vx_gpu_barrier"] = ""
  RET["vx_gpu_shared_f32"] = "ptr"; ARGS["vx_gpu_shared_f32"] = ""
  RET["vx_gpu_mma_tf32_m16n8k8"] = "void"
  ARGS["vx_gpu_mma_tf32_m16n8k8"] = "ptr, i32, float, float, float, float, float, float, float, float, float, float"
  RET["expf"] = "float"; ARGS["expf"] = "float"
  RET["sqrtf"] = "float"; ARGS["sqrtf"] = "float"
  if (MODE == "adapt") adapt(ARGV[1])
  else if (MODE == "json") record(ARGV[1])
  else fail("adapt_ir.awk: unknown MODE " MODE)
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

# A `define` line split into D_RET, D_NAME, D_ARGS, D_REST (between ")" and the last "{") and D_TAIL (after
# it); 0 if the line is not one.
function definition(s,   t, r) {
  if (s !~ "^define" WS "+") return 0
  t = s; sub("^define" WS "+", "", t)
  while (match(t, "^(hidden|internal|private|dso_local)" WS "+") && match(substr(t, RLENGTH + 1), "^[A-Za-z0-9_]+" WS "+@")) {
    sub("^[a-z_]+" WS "+", "", t)
  }
  if (!match(t, "^[A-Za-z0-9_]+" WS "+@[A-Za-z0-9_.$]+\\(")) return 0
  D_RET = t; sub(WS ".*", "", D_RET)
  t = substr(t, length(D_RET) + 1); sub("^" WS "+@", "", t)
  D_NAME = t; sub(/\(.*/, "", D_NAME)
  t = substr(t, length(D_NAME) + 2)
  if (!index(t, ")")) return 0
  D_ARGS = substr(t, 1, index(t, ")") - 1)
  t = substr(t, length(D_ARGS) + 2)
  r = t
  if (!match(r, /\{[^{]*$/)) return 0
  D_REST = substr(t, 1, RSTART - 1); D_TAIL = substr(t, RSTART + 1)
  return 1
}

# A `declare` line split into C_RET, C_NAME and C_ARGS; 0 if the line is not one DECL takes.
function declaration(s,   t) {
  if (s !~ "^declare" WS "+[A-Za-z0-9_]+" WS "+@[A-Za-z0-9_.$]+\\([^)]*\\)([ \t]+.*)?$") return 0
  t = s; sub("^declare" WS "+", "", t)
  C_RET = t; sub(WS ".*", "", C_RET)
  t = substr(t, length(C_RET) + 1); sub("^" WS "+@", "", t)
  C_NAME = t; sub(/\(.*/, "", C_NAME)
  t = substr(t, length(C_NAME) + 2)
  C_ARGS = substr(t, 1, index(t, ")") - 1)
  return 1
}

function normal_args(a,   n, P, i, s) {
  n = split(a, P, ",")
  s = ""
  for (i = 1; i <= n; i++) s = s (i > 1 ? ", " : "") trim(P[i])
  return s
}

function adapt(file,   L, n, i, s, entries, ne, j, A, na, arg, used, names, t, called, wrappers, mode, intrinsic,
               out, x, k, conv, stores) {
  n = lines(file, L)
  for (i = 1; i <= n; i++)
    if (L[i] ~ /^target (triple|datalayout)/) fail("expected portable IR without a host target; omit --host/--target")
  ne = 0
  for (i = 1; i <= n; i++) {
    if (!definition(L[i])) continue
    names[D_NAME] = 1
    if (index(D_NAME, PREFIX) == 1) ENTRY[++ne] = D_NAME
  }
  if (!ne) fail("no " PREFIX "* entry definitions")
  for (i = 1; i <= n; i++) {
    if (!definition(L[i]) || index(D_NAME, PREFIX) != 1) continue
    if (D_RET != "void") fail("GPU entry " D_NAME " must return void")
    na = split(D_ARGS, A, ",")
    for (j = 1; j <= na; j++) {
      arg = trim(A[j])
      if (arg != "" && arg !~ /^(ptr|i32|i64|float|double) %[-A-Za-z0-9_.]+$/) fail("unsupported entry parameter: " arg)
    }
  }
  # The ABI's externals are defined below; LLVM's intrinsics stay declared; anything else fails.
  for (i = 1; i <= n; i++) {
    if (!declaration(L[i])) continue
    if (C_NAME in RET) {
      if (C_RET != RET[C_NAME] || normal_args(C_ARGS) != ARGS[C_NAME])
        fail("ABI mismatch for " C_NAME ": ('" C_RET "', '" normal_args(C_ARGS) "'), expected ('" RET[C_NAME] "', '" ARGS[C_NAME] "')")
      used[C_NAME] = 1
      L[i] = ""
    } else if (index(C_NAME, "llvm.") != 1)
      fail("unsupported external @" C_NAME "; no CPU/runtime fallback permitted")
  }
  for (i = 1; i <= n; i++)
    if (L[i] ~ /^declare/ && !index(L[i], "@llvm.")) fail("unrecognized external declaration syntax")
  for (i = 1; i <= n; i++) {
    s = L[i]
    while (match(s, "(call|invoke)" WS "+[^@]*@[A-Za-z0-9_.$]+\\(")) {
      if (RSTART == 1 || !is_word(substr(s, RSTART - 1, 1))) {
        t = substr(s, RSTART, RLENGTH); sub(/^[^@]*@/, "", t); sub(/\($/, "", t)
        if (!(t in names) && !(t in used) && index(t, "llvm.") != 1) fail("unresolved function call in Vx IR")
      }
      s = substr(s, RSTART + 1)
    }
  }
  for (i = 1; i <= n; i++) {
    if (!definition(L[i])) continue
    L[i] = "define " (index(D_NAME, PREFIX) == 1 ? "ptx_kernel" : "internal") " " D_RET " @" D_NAME "(" D_ARGS ")" D_REST "{" D_TAIL
  }

  k = 0
  for (i = 1; i < INDEX_N; i += 2) {
    if (!(IX[i] in used)) continue
    wrappers[++k] = "declare i32 @llvm.nvvm.read.ptx.sreg." IX[i + 1] "()\ndefine internal i32 @" IX[i] "() alwaysinline {\n" \
                    "  %v = call i32 @llvm.nvvm.read.ptx.sreg." IX[i + 1] "()\n  ret i32 %v\n}"
  }
  split("down idx", M, " ")
  for (j = 1; j <= 2; j++) {
    mode = M[j]
    if (!(("vx_gpu_shuffle_" mode "_f32") in used)) continue
    intrinsic = "llvm.nvvm.shfl.sync." mode ".f32"
    wrappers[++k] = "declare float @" intrinsic "(i32, float, i32, i32) convergent\n" \
                    "define internal float @vx_gpu_shuffle_" mode "_f32(float %value, i32 %lane) alwaysinline convergent {\n" \
                    "  %v = call float @" intrinsic "(i32 -1, float %value, i32 %lane, i32 31)\n  ret float %v\n}"
  }
  if ("puts" in used) wrappers[++k] = "define internal void @puts(ptr %msg) alwaysinline {\n  ret void\n}"
  # A failed check's message (Vx #2215; puts before it): nothing to write to on the device, and the abort after
  # it traps. The same message through libc's write to stderr (Vx #2230).
  if ("vx_stderr_write" in used)
    wrappers[++k] = "define internal i64 @vx_stderr_write(ptr %msg, i64 %len) alwaysinline {\n  ret i64 %len\n}"
  if ("write" in used)
    wrappers[++k] = "define internal i64 @write(i32 %fd, ptr %msg, i64 %len) alwaysinline {\n  ret i64 %len\n}"
  # Newer vxc emits overflow/division checks that call abort; on the device that is a trap, which fails the
  # launch rather than continuing.
  if ("abort" in used)
    wrappers[++k] = "declare void @llvm.trap() noreturn\ndefine internal void @abort() noreturn {\n  call void @llvm.trap()\n  unreachable\n}"
  if ("vx_gpu_barrier" in used)
    wrappers[++k] = "declare void @llvm.nvvm.barrier0() convergent\n" \
                    "define internal void @vx_gpu_barrier() alwaysinline convergent {\n  call void @llvm.nvvm.barrier0()\n  ret void\n}"
  if ("vx_gpu_shared_f32" in used)
    wrappers[++k] = "@vx_gpu_shared_storage = internal addrspace(3) global [" SHARED " x float] undef, align 16\n" \
                    "define internal ptr @vx_gpu_shared_f32() alwaysinline {\n" \
                    "  %p = addrspacecast ptr addrspace(3) @vx_gpu_shared_storage to ptr\n  ret ptr %p\n}"
  if ("vx_gpu_mma_tf32_m16n8k8" in used) {
    if (SHARED < 320) fail("TF32 GEMM requires at least 320 shared floats")
    # Vx has a scalar C ABI, so bridge the aggregate MMA result through a lane-private four-float output region.
    # No arithmetic kernel is replaced.
    split("a0 a1 a2 a3 b0 b1", X, " ")
    conv = ""
    for (j = 1; j <= 6; j++)
      conv = conv (j > 1 ? "\n" : "") "  %" X[j] "t = call i32 asm \"cvt.rna.tf32.f32 $0, $1;\", \"=r,f\"(float %" X[j] ")"
    stores = ""
    for (j = 0; j < 4; j++)
      stores = stores (j ? "\n" : "") "  %d" j " = extractvalue {float, float, float, float} %d, " j "\n" \
               "  %p" j " = getelementptr float, ptr %base, i32 " j "\n  store float %d" j ", ptr %p" j ", align 4"
    wrappers[++k] = "define internal void @vx_gpu_mma_tf32_m16n8k8(ptr %out, i32 %offset,\n" \
      "    float %a0, float %a1, float %a2, float %a3, float %b0, float %b1,\n" \
      "    float %c0, float %c1, float %c2, float %c3) alwaysinline convergent {\n" conv "\n" \
      "  %d = call {float, float, float, float} asm sideeffect\n" \
      "    \"mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};\",\n" \
      "    \"=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f\"(i32 %a0t, i32 %a1t, i32 %a2t, i32 %a3t, i32 %b0t, i32 %b1t, float %c0, float %c1, float %c2, float %c3) convergent\n" \
      "  %base = getelementptr float, ptr %out, i32 %offset\n" stores "\n  ret void\n}"
  }
  if ("expf" in used)
    wrappers[++k] = "declare float @llvm.nvvm.ex2.approx.ftz.f(float)\ndefine internal float @expf(float %x) alwaysinline {\n" \
                    "  %base2 = fmul float %x, 0x3FF7154760000000\n  %y = call float @llvm.nvvm.ex2.approx.ftz.f(float %base2)\n" \
                    "  ret float %y\n}"
  if ("sqrtf" in used)
    wrappers[++k] = "declare float @llvm.sqrt.f32(float)\ndefine internal float @sqrtf(float %x) alwaysinline {\n" \
                    "  %y = call float @llvm.sqrt.f32(float %x)\n  ret float %y\n}"

  print "target triple = \"nvptx64-nvidia-cuda\""
  for (i = 1; i <= n; i++) print L[i]
  out = ""
  for (j = 1; j <= k; j++) out = out (j > 1 ? "\n" : "") wrappers[j]
  print ""
  print out
  for (j = 1; j <= ne; j++) print ENTRY[j] > ENTRIES_OUT
}

function q(s) {
  return json_str(s)
}

function tf(x) {
  return x ? "true" : "false"
}

function has(s,   i) {
  for (i = 1; i <= NPTX; i++) if (index(PTX[i], s)) return 1
  return 0
}

# The PTX holds exactly the entries, fully inlined (no device call), with hardware indexing; the record of it.
# The -v values: ENTRIES, ARCH, SOURCE_SHA, PTX_SHA, SHARED, and TOOL_VXC, TOOL_TRANSLATE, TOOL_OPT, TOOL_LLC; with
# ptxas PTXAS_VERSION (a file: `ptxas --version`), PTXAS_ARCH and CUBIN_SHA.
function record(file,   i, j, s, t, found, nf, want, nw, W, F, SEEN, nr, R, body, T, nt, target, version, o, nv, V) {
  NPTX = lines(file, PTX)
  nf = 0
  for (i = 1; i <= NPTX; i++) {
    s = PTX[i]
    while (match(s, "\\.visible" WS "+\\.entry" WS "+[A-Za-z0-9_]+\\(")) {
      t = substr(s, RSTART, RLENGTH); sub(/\($/, "", t); sub(/.*[ \t]/, "", t)
      F[++nf] = t; SEEN[t] = 1
      s = substr(s, RSTART + RLENGTH)
    }
  }
  nw = split(ENTRIES, W, " ")
  for (j = 1; j <= nw; j++) want[W[j]] = 1
  for (j = 1; j <= nw; j++) if (!(W[j] in SEEN)) found = 1
  for (j = 1; j <= nf; j++) if (!(F[j] in want)) found = 1
  if (found) fail("PTX entries differ: expected " pylist(W, nw) ", got " pylist(F, nf))
  for (i = 1; i <= NPTX; i++) {
    s = PTX[i]
    if (index(s, ".extern .func")) fail("PTX contains a device call; expected fully inlined device-only kernels")
    while (match(s, /call/)) {
      if ((RSTART == 1 || !is_word(substr(s, RSTART - 1, 1))) && !is_word(substr(s, RSTART + 4, 1)))
        fail("PTX contains a device call; expected fully inlined device-only kernels")
      s = substr(s, RSTART + 4)
    }
  }
  if ("glm_vx_gpu_gemm_tf32" in want) {
    body = ""
    for (i = 1; i <= NPTX; i++) body = body PTX[i] "\n"
    body = substr(body, index(body, ".visible .entry glm_vx_gpu_gemm_tf32(") + length(".visible .entry glm_vx_gpu_gemm_tf32("))
    if (index(body, ".visible .entry")) body = substr(body, 1, index(body, ".visible .entry") - 1)
    nt = split("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32|cvt.rna.tf32.f32|ld.shared.|st.shared.|bar.sync", T, "|")
    for (j = 1; j <= nt; j++) if (!index(body, T[j])) fail("TF32 GEMM is missing required PTX operation: " T[j])
  }
  # %ntid.x does not hold "%tid.x", nor %nctaid.x "%ctaid.x": the "%" starts the register's name.
  nv = split("%ctaid.x %nctaid.x %ntid.x %tid.x", R, " ")
  nr = 0
  for (j = 1; j <= nv; j++) if (has(R[j])) V[++nr] = R[j]
  nv = nr
  if (!nv) fail("PTX has no hardware thread/block indexing")
  for (i = 1; i <= NPTX; i++) {
    if (target == "" && PTX[i] ~ /^\.target [A-Za-z0-9_]+/) { target = PTX[i]; sub(/^\.target /, "", target); sub(/[^A-Za-z0-9_].*/, "", target) }
    if (version == "" && PTX[i] ~ /^\.version [0-9.]+/) { version = PTX[i]; sub(/^\.version /, "", version); sub(/[^0-9.].*/, "", version) }
  }
  if (target != ARCH || version == "") fail("PTX header does not match requested architecture")

  o = "{\n  \"entries\": " list(F, nf) ",\n  \"hardware_index_registers\": " list(V, nv)
  o = o ",\n  \"tensor_core_mma\": " tf(has("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"))
  o = o ",\n  \"tf32_rna_conversion\": " tf(has("cvt.rna.tf32.f32")) ",\n  \"warp_shuffle\": " tf(has("shfl.sync."))
  o = o ",\n  \"block_barrier\": " tf(has("bar.sync")) ",\n  \"shared_memory\": " tf(has(".shared "))
  o = o ",\n  \"device_exp2\": " tf(has("ex2.approx.ftz.f32")) ",\n  \"device_sqrt\": " tf(has("sqrt.rn.f32"))
  o = o ",\n  \"schema\": \"glm-vx-ptx-v1\",\n  \"arch\": " q(ARCH) ",\n  \"ptx_version\": " q(version)
  o = o ",\n  \"source_sha256\": " q(SOURCE_SHA) ",\n  \"ptx_sha256\": " q(PTX_SHA) ",\n  \"shared_floats\": " SHARED + 0
  o = o ",\n  \"gpu_execution_validated\": false,\n  \"tools\": {\n    \"vxc\": " q(TOOL_VXC) ",\n    \"mlir-translate\": " \
        q(TOOL_TRANSLATE) ",\n    \"opt\": " q(TOOL_OPT) ",\n    \"llc\": " q(TOOL_LLC) "\n  }"
  o = o ",\n  \"assembly_validated\": " tf(PTXAS_ARCH != "")
  if (PTXAS_ARCH != "") o = o ",\n  \"ptxas_version\": " q(stripped(PTXAS_VERSION)) ",\n  \"ptxas_arch\": " q(PTXAS_ARCH) \
                             ",\n  \"cubin_sha256\": " q(CUBIN_SHA)
  print o "\n}"
}

# A file's text with the whitespace at its ends removed, as Python's str.strip().
function stripped(file,   L, n, i, s) {
  n = lines(file, L)
  s = ""
  for (i = 1; i <= n; i++) s = s (i > 1 ? "\n" : "") L[i]
  return trim(s)
}

function list(A, n,   i, s) {
  if (n == 0) return "[]"
  s = "["
  for (i = 1; i <= n; i++) s = s (i > 1 ? "," : "") "\n    " q(A[i])
  return s "\n  ]"
}

function pylist(A, n,   i, s) {
  s = "["
  for (i = 1; i <= n; i++) s = s (i > 1 ? ", " : "") "'" A[i] "'"
  return s "]"
}
