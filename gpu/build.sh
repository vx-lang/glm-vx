#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# VX_GPU_ARCH is the PTX target: sm_80 PTX runs on every GPU we use (the driver JITs it on sm_90).
# PTXAS_ARCH is the GPU ptxas checks the PTX for; set it to the real device (sm_90 on an H100).
: "${VX_GPU_ARCH:=sm_80}"
: "${PTXAS_ARCH:=$VX_GPU_ARCH}"
extra=()
if [[ -n "${PTXAS:-}" ]]; then extra+=(--ptxas "$PTXAS" --ptxas-arch "$PTXAS_ARCH"); fi
mkdir -p gpu/build
bash gpu/toolchain/build_ptx.sh --source gpu/kernels.vx --output gpu/build/kernels.ptx --arch "$VX_GPU_ARCH" "${extra[@]}"
bash gpu/toolchain/build_ptx.sh --source gpu/fp8.vx --output gpu/build/fp8.ptx --arch "$VX_GPU_ARCH" "${extra[@]}"
bash gpu/toolchain/build_ptx.sh --source gpu/gemm.vx --output gpu/build/gemm.ptx --shared-floats 320 --arch "$VX_GPU_ARCH" "${extra[@]}"
bash gpu/toolchain/build_ptx.sh --source gpu/int4.vx --output gpu/build/int4.ptx --arch "$VX_GPU_ARCH" "${extra[@]}"
bash gpu/toolchain/build_ptx.sh --source gpu/fp8_batched.vx --output gpu/build/fp8_batched.ptx --arch "$VX_GPU_ARCH" "${extra[@]}"
bash gpu/toolchain/build_ptx.sh --source gpu/bf16.vx --output gpu/build/bf16.ptx --arch "$VX_GPU_ARCH" "${extra[@]}"
bash gpu/toolchain/build_ptx.sh --source gpu/topk.vx --output gpu/build/topk.ptx --arch "$VX_GPU_ARCH" "${extra[@]}"
# Activations to e4m3 per 128 columns for cuBLASLt's block-scaled FP8 matmul (gpu/cublaslt.py).
bash gpu/toolchain/build_ptx.sh --source gpu/fp8_quant.vx --output gpu/build/fp8_quant.ptx --arch "$VX_GPU_ARCH" "${extra[@]}"
# matvec_rows stages a whole row's products in shared memory: up to 8192 columns (32 KiB).
bash gpu/toolchain/build_ptx.sh --source gpu/matvec_rows.vx --output gpu/build/matvec_rows.ptx --shared-floats 8192 --arch "$VX_GPU_ARCH" "${extra[@]}"
