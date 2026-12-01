#!/bin/bash
# Build host/build/glm_decode (#71, step 3): one GPU's GLM decode step with no Python. The packages:
# gpu_sys (host/gpu_sys, trusted: the CUDA driver calls), glm_decode (host/glm_decode: the engine),
# reader (reader/src: the model folder's reader) and front (front/src: its JSON parser), the last
# three built with `--no-trusted-code`. The engine launches gpu/build's PTX (gpu/build.sh,
# gpu/spawn/build.sh), which it reads at run time.
#
# VXC, VX_RUNTIME_DIR, VX_SHIMS_DIR, CUDA_HOME, CC and PYTHON as host/build.sh takes them.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${VXC:=vxc}"
if [[ -n ${VX_TOOLCHAIN:-} ]]; then : "${VX_RUNTIME_DIR:=$VX_TOOLCHAIN/lib}"; fi
: "${VX_RUNTIME_DIR:=$(dirname "$(command -v "$VXC")")}"
if [[ -n ${VX_DISPATCH_LIB:-} ]]; then : "${VX_SHIMS_DIR:=$(dirname "$VX_DISPATCH_LIB")}"; fi
: "${VX_SHIMS_DIR:=$(dirname "$(find "$VX_RUNTIME_DIR/build" -name libvx_cuda_dispatch.so -newer "$VXC" 2>/dev/null | head -1 || true)")}"
: "${CUDA_HOME:=/usr/local/cuda}"
: "${CC:=clang}"
: "${PYTHON:=python3}"
: "${MACHINE:=../gpu/spawn/machine-sm90.vx}"
[[ -f $VX_SHIMS_DIR/libvx_cuda_dispatch.so ]] || { echo "no libvx_cuda_dispatch.so in VX_SHIMS_DIR=$VX_SHIMS_DIR" >&2; exit 1; }
command -v z3 > /dev/null || { echo "vxc's prover runs z3, which is not on PATH (apt install z3)" >&2; exit 1; }
mkdir -p build
if [[ -z ${CUBLASLT_LIB:-} ]]; then
  CUBLASLT_LIB=$(cd .. && "$PYTHON" -c 'from gpu import cublaslt as L; print(L.load_library()._name)')
fi
if [[ $CUBLASLT_LIB != */* ]]; then
  for d in "$CUDA_HOME/lib64" $(ldconfig -p 2>/dev/null | sed -n "s|.*$CUBLASLT_LIB .*=> \(.*\)/[^/]*$|\1|p"); do
    [[ -f $d/$CUBLASLT_LIB ]] && { CUBLASLT_LIB=$d/$CUBLASLT_LIB; break; }
  done
fi
[[ -f $CUBLASLT_LIB ]] || { echo "no libcublasLt found (CUBLASLT_LIB=$CUBLASLT_LIB)" >&2; exit 1; }
CUBLASLT_DIR=$(dirname "$(realpath "$CUBLASLT_LIB")")

# The kernels the engine calls directly, as Vx functions (glm_decode/direct.vx): the package
# glm_kernels (build/decode_kernels/kernels.vx), pasted as gpu/spawn/build.py pastes one kernel:
# each `// spawn-include:` helper once (a path from the kernel's own folder), then the `-`
# variant's helper. On gpu_sys's PTX path stay:
# - the kernels with a `// spawn-maxnreg` budget, which a direct call would drop (Vx #3463);
# - the two whose tensors have three dimensions (mla_flash_merge_at, mla_q_rope_bf16_at): a view of
#   device memory has one or two in Vx 8b95 (tensor_view_1d, tensor_view_2d);
# - index_mma/index_scores_mma_hist_at, whose warp is PTX inline assembly in an mlir! block: vxc
#   also compiles a direct kernel for the host, and llc aborts on that block for x86-64
#   (index_mma/build.sh builds it as PTX only, with no host library, for the same reason);
# - the hand kernels of gpu/kernels.vx.
# The program is compiled at vxc's default -O, as build.py compiles each kernel: the device image
# follows the -O level, and it must be build.py's PTX. A kernel's `// spawn-vxc:` flags
# (topk_select_bitmap_at: -fweak-relaxed-atomics) hold for the whole program, so every direct kernel
# that has flags must have the same ones; check_decode.py --static then shows that each direct
# kernel's code in the program is still build.py's.
SPAWN=../gpu/spawn
DIRECT="decode_inputs argmax_pair bf16_matvec4 decode_next fp8_matvec_cols_cvt fp8_matvec_heads_cvt kv_rows_bf16_at
        topk_select_bitmap_at"
mkdir -p build/decode_kernels
helpers=()
add_helper() {
  local h real
  real=$(realpath "$1")
  for h in "${helpers[@]}"; do [[ $(realpath "$h") == "$real" ]] && return; done
  helpers+=("$1")
}
unset VXC_FLAGS
for k in $DIRECT; do
  src=$SPAWN/$k.vx
  dir=$(dirname "$src")
  [[ -f $src ]] || { echo "no kernel $src" >&2; exit 1; }
  if grep -q '^//[[:space:]]*spawn-maxnreg:' "$src"; then
    echo "$k has a // spawn-maxnreg budget, which a direct call would drop" >&2; exit 1
  fi
  flags=$(sed -n 's|^//[[:space:]]*spawn-vxc:[[:space:]]*\(-f[A-Za-z0-9_-]*\)[[:space:]]*$|\1|p' "$src" | sort | tr '\n' ' ')
  if [[ -n $flags ]]; then
    if [[ -n ${VXC_FLAGS+set} && $VXC_FLAGS != "$flags" ]]; then
      echo "$k needs the vxc flags $flags, another direct kernel $VXC_FLAGS: a flag holds for the whole program" >&2; exit 1
    fi
    VXC_FLAGS=$flags
  fi
  for inc in $(sed -n 's|^//[[:space:]]*spawn-include:[[:space:]]*\([^[:space:]]*\)[[:space:]]*$|\1|p' "$src"); do
    add_helper "$dir/$inc"
  done
  variant=$(sed -n 's|^//[[:space:]]*spawn-variant:[[:space:]]*-[[:space:]][[:space:]]*\(.*\)$|\1|p' "$src")
  if [[ -n $variant ]]; then
    read -r inc machine <<< "$variant"
    if [[ -n ${machine:-} && $(realpath "$dir/$machine") != $(realpath "$MACHINE") ]]; then
      echo "$k's variant is for $machine, but MACHINE is $MACHINE" >&2; exit 1
    fi
    add_helper "$dir/$inc"
  elif grep -q '^//[[:space:]]*spawn-variant:' "$src"; then
    echo "$k has no \`-\` variant" >&2; exit 1
  fi
done
sources=("${helpers[@]}")
for k in $DIRECT; do sources+=("$SPAWN/$k.vx"); done
gen=build/decode_kernels/kernels.vx
{
  echo "// Generated by host/decode/build.sh from: ${sources[*]#$SPAWN/}. Do not edit."
  grep -h '^import ' "${sources[@]}" | sort -u
  for s in "${sources[@]}"; do
    echo "// --- ${s#$SPAWN/}"
    grep -v '^import ' "$s"
  done
} > $gen.new
mv $gen.new $gen
echo "${VXC_FLAGS:-}" > build/decode_kernels/vxc-flags.txt
echo "$DIRECT" | tr -s ' \n' '\n' | sed '/^$/d' > build/decode_kernels/direct.txt

# GLM_DECODE_PROGRAM=0: only the package above (host/serve/build.sh builds glm-vx-serve with it).
[[ ${GLM_DECODE_PROGRAM:-1} == 0 ]] && { echo "built: host/build/decode_kernels"; exit 0; }
LLVM_LIB=$(llvm-config --libdir)
packages=(--package gpu_sys="$PWD/gpu_sys" --package glm_decode="$PWD/glm_decode" --package reader="$PWD/../reader/src"
          --package front="$PWD/../front/src" --package glm_kernels="$PWD/build/decode_kernels")
untrusted=(--no-trusted-code glm_decode --no-trusted-code reader --no-trusted-code front)
"$VXC" --machine "$MACHINE" ${VXC_FLAGS:-} glm_decode.vx "${packages[@]}" "${untrusted[@]}" --action emit-obj -o build/glm_decode.o
"$CC" build/glm_decode.o -o build/glm_decode -rdynamic -Wl,-rpath,"$LLVM_LIB" -Wl,-rpath,"$VX_RUNTIME_DIR" \
  -Wl,-rpath,"$VX_SHIMS_DIR" "$LLVM_LIB/libmlir_c_runner_utils.so" "$LLVM_LIB/libmlir_runner_utils.so" \
  "$VX_RUNTIME_DIR/libvx_std_core.so" "$VX_SHIMS_DIR/libvx_mlir_shims.so" "$VX_SHIMS_DIR/libvx_cuda_dispatch.so" \
  "$CUBLASLT_LIB" -Wl,-rpath,"$CUBLASLT_DIR" -Wl,--allow-shlib-undefined -L"$CUDA_HOME/lib64/stubs" -lcuda -lm
"$VXC" --machine "$MACHINE" ${VXC_FLAGS:-} glm_decode.vx "${packages[@]}" "${untrusted[@]}" --audit > build/glm_decode-audit.txt 2>&1
echo "built: host/build/glm_decode"
