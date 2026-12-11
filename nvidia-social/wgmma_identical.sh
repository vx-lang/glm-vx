#!/usr/bin/env bash
# Demo step 3 (demo-idea.md): the FP8 GEMM with its wgmma as hand-written inline asm against the same GEMM with
# wgmma as MLIR NVVM ops. ptxas gives both the same registers, both have the same 4 wgmma (QGMMA) instructions, and
# the two cubins are the same bytes. set -x prints every command before it runs. Needs ptxas and nvdisasm that know
# sm_90a: on PATH, in /usr/local/cuda/bin, or named by PTXAS=... NVDISASM=... (exported). The cubins go to /tmp.
set -e
PATH=${PTXAS:+$(dirname "$PTXAS"):}${NVDISASM:+$(dirname "$NVDISASM"):}$PATH:/usr/local/cuda/bin
cd "$(dirname "$0")/kernels"
set -x
ptxas -arch=sm_90a -v wgmma/fp8_gemm_m64.hand-asm.ptx -o /tmp/w_hand.cubin
ptxas -arch=sm_90a -v wgmma/fp8_gemm_m64.nvvm-ops.ptx -o /tmp/w_ops.cubin
grep -c QGMMA <<< "$(nvdisasm /tmp/w_hand.cubin)"
grep -c QGMMA <<< "$(nvdisasm /tmp/w_ops.cubin)"
if cmp /tmp/w_hand.cubin /tmp/w_ops.cubin; then { set +x; } 2> /dev/null; echo "BYTE-IDENTICAL: the two cubins are the same bytes"; fi
