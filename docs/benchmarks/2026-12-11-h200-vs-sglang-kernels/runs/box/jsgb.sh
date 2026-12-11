#!/bin/bash
# On the 1x H200 box: glm-vx's decode kernels against SGLang 0.5.22's on the same inputs
# (docs/benchmarks/2026-12-11-h200-vs-sglang-kernels). Resumable: each step is skipped when its output is there.
# Ends with JOB-DONE (all outputs) or JOB-FAILED <step>.
set -u
D=$HOME/sgb; cd $D
O=$D/out; mkdir -p $O
log() { echo "$(date -u +%T) $*" | tee -a $D/jsgb.log; }
fail() { log "JOB-FAILED $*"; exit 1; }
B=repo/docs/benchmarks/2026-12-11-h200-vs-sglang-kernels
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
log "start on $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
[[ -f repo/README.md ]] || { mkdir -p repo && tar -xzf repo.tar.gz -C repo; } || fail untar-repo
[[ -f build/spawn/copy.ptx ]] || { mkdir -p build && tar -xzf build-spawn.tar.gz -C build; } || fail untar-build
python3 -c 'import ensurepip' 2> /dev/null || { sudo apt-get update -q > apt.log 2>&1; sudo DEBIAN_FRONTEND=noninteractive \
  apt-get install -y -q python3.12-venv >> apt.log 2>&1; } || fail apt
[[ -x venv-ours/bin/python ]] && venv-ours/bin/python -c 'import numpy' 2> /dev/null \
  || { rm -rf venv-ours && python3 -m venv venv-ours && venv-ours/bin/pip install -q numpy > pip-ours.log 2>&1; } || fail venv-ours
# SGLang's venv in the background while the inputs are made and glm-vx's side runs
if ! venv-sgl/bin/python -c 'import sglang' 2> /dev/null; then
  ( rm -rf venv-sgl && python3 -m venv venv-sgl && venv-sgl/bin/pip install -q uv && \
    venv-sgl/bin/uv pip install --python venv-sgl/bin/python "sglang==0.5.22" && echo PIP-OK ) > pip-sgl.log 2>&1 &
  PIP=$!
fi
if [[ ! -f data/ref-o_proj.npy ]]; then
  venv-ours/bin/python $B/cases.py make data > cases.log 2>&1 && venv-ours/bin/python $B/cases.py ref data >> cases.log 2>&1 || fail cases
  log "inputs and reference made"
fi
if [[ ! -f $O/ours.json ]]; then
  venv-ours/bin/python $B/ours.py --data data --spawn build/spawn --out $O > $O/ours.log 2>&1 || { tail -n 20 $O/ours.log; fail ours; }
  log "glm-vx side done"
fi
if [[ -n ${PIP:-} ]]; then wait $PIP; fi
grep -q PIP-OK pip-sgl.log 2> /dev/null || venv-sgl/bin/python -c 'import sglang' 2> /dev/null || { tail -n 20 pip-sgl.log; fail pip-sgl; }
venv-sgl/bin/uv pip freeze --python venv-sgl/bin/python 2> /dev/null | grep -iE '^(sglang|torch|triton|sgl|flashinfer|nvidia-cuda-runtime|deep)' > $O/sgl-versions.txt
if [[ ! -f $O/sglang.json ]]; then
  venv-sgl/bin/python $B/sglang_side.py --data data --config repo/metadata --out $O > $O/sglang.log 2>&1 || { tail -n 30 $O/sglang.log; fail sglang; }
  log "SGLang side done: $(tail -n 1 $O/sglang.log)"
fi
# Each kernel's time at M = 1 and 16, from nsys (--cuda-graph-trace=node), both sides
NSYS=$(command -v nsys || ls /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2> /dev/null | head -1)
if [[ -n $NSYS ]]; then
  for m in 1 16; do
    for side in ours sglang; do
      [[ -f $O/kstats-$side-M$m.txt ]] && continue
      if [[ $side == ours ]]; then cmd=(venv-ours/bin/python $B/ours.py --spawn build/spawn); else cmd=(venv-sgl/bin/python $B/sglang_side.py --config repo/metadata --port 2952$m); fi
      timeout 1800 $NSYS profile -o $O/nsys-$side-M$m --force-overwrite true --trace=cuda --cuda-graph-trace=node \
        "${cmd[@]}" --data data --out $O/nsys-tmp-$side --ms $m --repeats 10 --rounds 1 > $O/nsys-$side-M$m.log 2>&1 \
        && $NSYS export --type sqlite --output $O/nsys-$side-M$m.sqlite $O/nsys-$side-M$m.nsys-rep > /dev/null 2>&1 \
        && venv-ours/bin/python kstats.py $O/nsys-$side-M$m.sqlite . > $O/kstats-$side-M$m.txt \
        || log "nsys $side M=$m failed (see out/nsys-$side-M$m.log)"
      rm -f $O/nsys-$side-M$m.nsys-rep
    done
  done
  log "nsys done"
else
  log "no nsys: per-kernel split skipped"
fi
venv-ours/bin/python $B/compare.py data $O > $O/table.md 2> $O/compare.err || fail compare
nvidia-smi > $O/nvidia-smi.txt; uname -a > $O/uname.txt
log "JOB-DONE"
