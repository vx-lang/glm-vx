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
LLVM_LIB=$(llvm-config --libdir)
packages=(--package gpu_sys="$PWD/gpu_sys" --package glm_decode="$PWD/glm_decode" --package reader="$PWD/../reader/src"
          --package front="$PWD/../front/src")
untrusted=(--no-trusted-code glm_decode --no-trusted-code reader --no-trusted-code front)
"$VXC" --machine "$MACHINE" glm_decode.vx "${packages[@]}" "${untrusted[@]}" --action emit-obj -o build/glm_decode.o
"$CC" build/glm_decode.o -o build/glm_decode -rdynamic -Wl,-rpath,"$LLVM_LIB" -Wl,-rpath,"$VX_RUNTIME_DIR" \
  -Wl,-rpath,"$VX_SHIMS_DIR" "$LLVM_LIB/libmlir_c_runner_utils.so" "$LLVM_LIB/libmlir_runner_utils.so" \
  "$VX_RUNTIME_DIR/libvx_std_core.so" "$VX_SHIMS_DIR/libvx_mlir_shims.so" "$VX_SHIMS_DIR/libvx_cuda_dispatch.so" \
  "$CUBLASLT_LIB" -Wl,-rpath,"$CUBLASLT_DIR" -Wl,--allow-shlib-undefined -L"$CUDA_HOME/lib64/stubs" -lcuda -lm
"$VXC" --machine "$MACHINE" glm_decode.vx "${packages[@]}" "${untrusted[@]}" --audit > build/glm_decode-audit.txt 2>&1
echo "built: host/build/glm_decode"
