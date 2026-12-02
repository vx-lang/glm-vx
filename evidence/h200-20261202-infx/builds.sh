#!/bin/bash
# glm-vx main's builds with Vx 8b955de6e, while GLM-5.3 downloads: the PTX, the spawn kernels, the FP8 GEMMs, the front
# end and glm-vx-serve. One line of ~/glm-h200/builds.log a build; BUILDS-OK or BUILDS-FAILED last. Resumable.
set -u
D=$HOME/glm-h200; L=$D/builds.log; mkdir -p $D/bench-out; cd $D/repo; . $D/env-8b95.sh
for b in gpu/build.sh gpu/spawn/build.sh gpu/spawn/fp8_gemm/build.sh front/build.sh host/serve/build.sh; do
  grep -q "^$b rc=0 " $L 2> /dev/null && continue
  t0=$(date +%s); env -u PTXAS bash $b > $D/bench-out/build-$(echo $b | tr / -).log 2>&1
  echo "$b rc=$? $(( $(date +%s) - t0 ))s" >> $L
done
sync   # a preemption loses writes not yet on disk
if [[ -x host/build/glm-vx-serve && -x front/build/glm-vx-front ]]; then echo "BUILDS-OK $(date -u +%T)" >> $L
else echo "BUILDS-FAILED $(date -u +%T)" >> $L; fi
