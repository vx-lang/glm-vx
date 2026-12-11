#!/bin/bash
# The whole benchmark on a fresh 1x H200 box (Ubuntu 24.04, NVIDIA driver 580, /usr/local/cuda): what runs/box/jsgb.sh,
# jsgb2.sh and jsgb3.sh did in three rounds on 2026-12-11, in one script. In ~/sgb it needs repo.tar.gz (this repo) and
# build-spawn.tar.gz (a build's gpu/build/spawn, made by the Vx toolchain glm-vx pins).
# Outputs: out-read/ (the read flush: tables, timelines) and out-copy/ (the copy flush). Ends with JOB-DONE.
set -u
D=$HOME/sgb; cd $D
log() { echo "$(date -u +%T) $*" | tee -a $D/job.log; }
fail() { log "JOB-FAILED $*"; exit 1; }
B=repo/docs/benchmarks/2026-12-11-h200-vs-sglang-kernels
# SGLang's JIT kernels need ninja (in its venv) on PATH, Triton's launcher needs Python.h (python3.12-dev)
export CUDA_HOME=/usr/local/cuda PATH=$D/venv-sgl/bin:/usr/local/cuda/bin:$PATH
log "start on $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
[[ -f repo/README.md ]] || { mkdir -p repo && tar -xzf repo.tar.gz -C repo; } || fail untar-repo
[[ -f build/spawn/copy.ptx ]] || { mkdir -p build && tar -xzf build-spawn.tar.gz -C build; } || fail untar-build
[[ -f /usr/include/python3.12/Python.h ]] && python3 -c 'import ensurepip' 2> /dev/null || { sudo apt-get update -q > apt.log 2>&1; \
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3.12-venv python3.12-dev >> apt.log 2>&1; } || fail apt
venv-ours/bin/python -c 'import numpy' 2> /dev/null \
  || { rm -rf venv-ours && python3 -m venv venv-ours && venv-ours/bin/pip install -q numpy > pip-ours.log 2>&1; } || fail venv-ours
if ! venv-sgl/bin/python -c 'import sglang' 2> /dev/null; then
  ( rm -rf venv-sgl && python3 -m venv venv-sgl && venv-sgl/bin/pip install -q uv && \
    venv-sgl/bin/uv pip install --python venv-sgl/bin/python "sglang==0.5.22" && echo PIP-OK ) > pip-sgl.log 2>&1 &
  PIP=$!
fi
if [[ ! -f data/ref-o_proj.npy ]]; then
  venv-ours/bin/python $B/cases.py make data > cases.log 2>&1 && venv-ours/bin/python $B/cases.py ref data >> cases.log 2>&1 || fail cases
fi
for f in read copy; do
  O=$D/out-$f; mkdir -p $O
  [[ -f $O/ours.json ]] || venv-ours/bin/python $B/ours.py --data data --spawn build/spawn --out $O --flush $f > $O/ours.log 2>&1 || fail ours-$f
done
log "glm-vx side done"
if [[ -n ${PIP:-} ]]; then wait $PIP; fi
venv-sgl/bin/python -c 'import sglang' 2> /dev/null || fail pip-sgl
venv-sgl/bin/uv pip freeze --python venv-sgl/bin/python 2> /dev/null | grep -iE '^(sglang|torch|triton|sgl|flashinfer|nvidia-cuda-runtime)' > out-read/sgl-versions.txt
for f in read copy; do
  O=$D/out-$f
  [[ -f $O/sglang.json ]] || venv-sgl/bin/python $B/sglang_side.py --data data --config repo/metadata --out $O --flush $f > $O/sglang.log 2>&1 || fail sglang-$f
  log "SGLang $f flush: $(tail -n 1 $O/sglang.log)"
done
# Timelines of the timed loop only (each op's kernels a replay), read flush, M = 1 and 4
NSYS=$(command -v nsys || ls /opt/nvidia/nsight-systems/*/bin/nsys 2> /dev/null | head -1)
R=$D/out-read
for m in 1 4; do
  for side in ours sglang; do
    n=timeline-$side-M$m
    [[ -s $R/$n.txt ]] && continue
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
for f in read copy; do venv-ours/bin/python $B/compare.py data out-$f > out-$f/table.md 2> out-$f/compare.err || fail compare-$f; done
nvidia-smi > out-read/nvidia-smi.txt; uname -a > out-read/uname.txt
log "JOB-DONE"
