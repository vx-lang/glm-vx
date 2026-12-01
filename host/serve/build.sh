#!/bin/bash
# Build host/build/glm-vx-serve (#71, steps 5 and 6): the engine with no Python. The packages:
# glm_serve (host/glm_serve: the scheduler, the link, the followers), glm_decode (the model on the
# GPUs), reader and front, all built with `--no-trusted-code`; the trusted ones are gpu_sys (the CUDA
# driver and cuBLASLt calls) and proc_sys (host/proc_sys: pipes, posix_spawn, waitpid, kill). Also
# host/build/sample_check, which tests/test_vx_engine.py compares with numpy's sampling.
#
# The direct kernels' package (host/build/decode_kernels) comes from host/decode/build.sh, which this
# script runs with GLM_DECODE_PROGRAM=0. VXC, VX_RUNTIME_DIR, VX_SHIMS_DIR, CUDA_HOME, CC and PYTHON as
# host/build.sh takes them. The program needs no GPU to build, and none with --test-model to run.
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
export VXC VX_RUNTIME_DIR VX_SHIMS_DIR CUDA_HOME CC PYTHON MACHINE
GLM_DECODE_PROGRAM=0 bash decode/build.sh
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
VXC_FLAGS=$(cat build/decode_kernels/vxc-flags.txt)

LLVM_LIB=$(llvm-config --libdir)
packages=(--package gpu_sys="$PWD/gpu_sys" --package glm_decode="$PWD/glm_decode" --package reader="$PWD/../reader/src"
          --package front="$PWD/../front/src" --package glm_kernels="$PWD/build/decode_kernels"
          --package glm_serve="$PWD/glm_serve" --package proc_sys="$PWD/proc_sys")
untrusted=(--no-trusted-code glm_serve --no-trusted-code glm_decode --no-trusted-code reader --no-trusted-code front)
"$VXC" --machine "$MACHINE" $VXC_FLAGS glm_serve.vx "${packages[@]}" "${untrusted[@]}" --action emit-obj -o build/glm-vx-serve.o
"$CC" build/glm-vx-serve.o -o build/glm-vx-serve -rdynamic -Wl,-rpath,"$LLVM_LIB" -Wl,-rpath,"$VX_RUNTIME_DIR" \
  -Wl,-rpath,"$VX_SHIMS_DIR" "$LLVM_LIB/libmlir_c_runner_utils.so" "$LLVM_LIB/libmlir_runner_utils.so" \
  "$VX_RUNTIME_DIR/libvx_std_core.so" "$VX_SHIMS_DIR/libvx_mlir_shims.so" "$VX_SHIMS_DIR/libvx_cuda_dispatch.so" \
  "$CUBLASLT_LIB" -Wl,-rpath,"$CUBLASLT_DIR" -Wl,--allow-shlib-undefined -L"$CUDA_HOME/lib64/stubs" -lcuda -lm
"$VXC" --machine "$MACHINE" $VXC_FLAGS glm_serve.vx "${packages[@]}" "${untrusted[@]}" --audit > build/glm-vx-serve-audit.txt 2>&1

# The sampling check: glm_serve::sample alone, on the CPU.
"$VXC" serve_check/sample_check.vx --package glm_serve="$PWD/glm_serve" --package front="$PWD/../front/src" \
  --no-trusted-code glm_serve --no-trusted-code front --action emit-obj -o build/sample_check.o
"$CC" build/sample_check.o -o build/sample_check -Wl,-rpath,"$LLVM_LIB" -Wl,-rpath,"$VX_RUNTIME_DIR" \
  -Wl,-rpath,"$VX_SHIMS_DIR" "$LLVM_LIB/libmlir_c_runner_utils.so" "$LLVM_LIB/libmlir_runner_utils.so" \
  "$VX_RUNTIME_DIR/libvx_std_core.so" "$VX_SHIMS_DIR/libvx_mlir_shims.so" -Wl,--allow-shlib-undefined -lm
echo "built: host/build/glm-vx-serve host/build/sample_check"
