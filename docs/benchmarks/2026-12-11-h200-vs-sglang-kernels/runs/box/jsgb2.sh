#!/bin/bash
# Round 2 on the box (after jsgb.sh: venvs, inputs, reference, glm-vx's side with the copy flush in out/):
# SGLang with ninja on PATH and Python.h installed; both sides with --flush read in out-read/, SGLang with
# --flush copy in out/; nsys at M = 1 and 16 (read flush) for the per-kernel split; the tables. JOB-DONE at the end.
set -u
D=$HOME/sgb; cd $D
log() { echo "$(date -u +%T) $*" | tee -a $D/jsgb.log; }
B=repo/docs/benchmarks/2026-12-11-h200-vs-sglang-kernels
export CUDA_HOME=/usr/local/cuda PATH=$D/venv-sgl/bin:/usr/local/cuda/bin:$PATH
R=$D/out-read; C=$D/out; mkdir -p $R
log "round 2"
[[ -f $R/ours.json ]] || { venv-ours/bin/python $B/ours.py --data data --spawn build/spawn --out $R --flush read > $R/ours.log 2>&1 \
  && log "glm-vx read flush done" || log "glm-vx read flush FAILED"; }
[[ -f $R/sglang.json ]] || { venv-sgl/bin/python $B/sglang_side.py --data data --config repo/metadata --out $R --flush read > $R/sglang.log 2>&1; \
  log "SGLang read flush: $(tail -n 1 $R/sglang.log)"; }
if ! python3 -c "import json,sys; sys.exit(0 if json.load(open('$C/sglang.json')).get('flush') == 'copy' and not json.load(open('$C/sglang.json'))['errors'] else 1)" 2> /dev/null; then
  venv-sgl/bin/python $B/sglang_side.py --data data --config repo/metadata --out $C --flush copy > $C/sglang.log 2>&1
  log "SGLang copy flush: $(tail -n 1 $C/sglang.log)"
fi
NSYS=$(command -v nsys || ls /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2> /dev/null | head -1)
for m in 1 16; do
  for side in ours sglang; do
    [[ -s $R/kstats-$side-M$m.txt ]] && continue
    if [[ $side == ours ]]; then cmd=(venv-ours/bin/python $B/ours.py --spawn build/spawn); else cmd=(venv-sgl/bin/python $B/sglang_side.py --config repo/metadata --port 2953$m); fi
    timeout 1800 $NSYS profile -o $R/nsys-$side-M$m --force-overwrite true --trace=cuda --cuda-graph-trace=node \
      "${cmd[@]}" --data data --out $R/nsys-tmp-$side --ms $m --repeats 10 --rounds 1 > $R/nsys-$side-M$m.log 2>&1 \
      && $NSYS export --type sqlite --force-overwrite true --output $R/nsys-$side-M$m.sqlite $R/nsys-$side-M$m.nsys-rep > /dev/null 2>&1 \
      && venv-ours/bin/python kstats.py $R/nsys-$side-M$m.sqlite . > $R/kstats-$side-M$m.txt \
      || log "nsys $side M=$m failed (see out-read/nsys-$side-M$m.log)"
    rm -f $R/nsys-$side-M$m.nsys-rep
  done
done
log "nsys done"
venv-ours/bin/python $B/compare.py data $R > $R/table.md 2> $R/compare.err
venv-ours/bin/python $B/compare.py data $C > $C/table.md 2> $C/compare.err
nvidia-smi > $R/nvidia-smi.txt; uname -a > $R/uname.txt; cp out/sgl-versions.txt $R/ 2> /dev/null
log "JOB-DONE"
