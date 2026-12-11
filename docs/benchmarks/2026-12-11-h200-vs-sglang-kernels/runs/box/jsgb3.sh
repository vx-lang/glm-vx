#!/bin/bash
# Round 3: nsys of the timed loop only (cudaProfilerApi range), both sides, read flush, M = 1 and 4; timeline.py per op.
set -u
D=$HOME/sgb; cd $D
log() { echo "$(date -u +%T) $*" | tee -a $D/jsgb.log; }
B=repo/docs/benchmarks/2026-12-11-h200-vs-sglang-kernels
export CUDA_HOME=/usr/local/cuda PATH=$D/venv-sgl/bin:/usr/local/cuda/bin:$PATH
R=$D/out-read; NSYS=$(command -v nsys || ls /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2> /dev/null | head -1)
log "round 3 (nsys timelines)"
for m in 1 4; do
  for side in ours sglang; do
    n=tl-$side-M$m
    if [[ $side == ours ]]; then cmd=(venv-ours/bin/python $B/ours.py --spawn build/spawn); else cmd=(venv-sgl/bin/python $B/sglang_side.py --config repo/metadata --port 2954$m); fi
    timeout 1800 $NSYS profile -o $R/$n --force-overwrite true --trace=cuda --cuda-graph-trace=node \
      --capture-range=cudaProfilerApi --capture-range-end=stop \
      "${cmd[@]}" --data data --out $R/$n-run --ms $m --repeats 10 --rounds 1 > $R/$n.log 2>&1 \
      && $NSYS export --type sqlite --force-overwrite true --output $R/$n.sqlite $R/$n.nsys-rep > /dev/null 2>&1 \
      && venv-ours/bin/python $B/timeline.py $R/$n.sqlite $R/$n-run/$side.json > $R/$n.txt 2>&1 \
      || log "nsys $n failed"
    rm -f $R/$n.nsys-rep
  done
done
log "JOB-DONE round 3"
