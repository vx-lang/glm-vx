#!/usr/bin/env bash
# Demo step 2 (demo-idea.md): the MoE down kernel with an inline-PTX core against the plain-Vx one, as ptxas
# compiles them for the H200: registers and spills, then the tensor-core (HMMA) instructions in each. set -x prints
# every command before it runs. Needs ptxas and nvdisasm that know sm_90a: on PATH, in /usr/local/cuda/bin, or named
# by PTXAS=... NVDISASM=... (exported). Runs from anywhere; the cubins go to /tmp.
set -e
PATH=${PTXAS:+$(dirname "$PTXAS"):}${NVDISASM:+$(dirname "$NVDISASM"):}$PATH:/usr/local/cuda/bin
cd "$(dirname "$0")/kernels"
set -x
ptxas -arch=sm_90a -v moe-down/hand-ptx.compiled.ptx -o /tmp/hand.cubin
ptxas -arch=sm_90a -v moe-down/vx-matmul.compiler.ptx -o /tmp/vx.cubin
grep -c HMMA <<< "$(nvdisasm -c /tmp/hand.cubin)"
grep -c HMMA <<< "$(nvdisasm -c /tmp/vx.cubin)"
