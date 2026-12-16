#!/usr/bin/env bash
# Build the block-FP8 GEMM (sm_90a) into gpu/build/spawn/fp8_gemm/: the kernel variants and the
# split-K reduction, with machine-sm90a.vx. Not part of gpu/spawn/build.sh (whose kernels are
# sm_80). Needs a vxc from Vx main (which has #1989, sm_90a; #1995, dynamic shared memory; #1996,
# aligned(N); and #2058, REG tensors, which replaced #1991) with #2065 (grid/block). The grouped
# kernel also needs #3664 (DisjointRanges, in main) and #3670 (parts of parts of a lane index). With
# PTXAS set, each kernel is assembled for sm_90a and the script prints its registers, stack, spills
# and shared memory.
set -euo pipefail
cd "$(dirname "$0")/../../.."
: "${OUT:=gpu/build/spawn/fp8_gemm}"
mkdir -p "$OUT"
extra=()
if [[ -n "${PTXAS:-}" ]]; then extra+=(--ptxas "$PTXAS"); fi
for source in gpu/spawn/fp8_gemm/fp8_gemm_*.vx; do
  name=$(basename "$source" .vx)
  bash gpu/spawn/build_kernel.sh --source "$source" --output "$OUT/$name.ptx" --ptx-version 8.3 \
    --machine gpu/spawn/fp8_gemm/machine-sm90a.vx "${extra[@]}"
  if grep -q __local_depot "$OUT/$name.ptx"; then echo "$name: PTX has a __local_depot" >&2; exit 1; fi
  if [[ -n "${PTXAS:-}" ]]; then
    "${AWK:-awk}" -f gpu/toolchain/json.awk -f gpu/spawn/spawn.awk -v MODE=ptxas_summary "$OUT/$name.json"
  fi
done
