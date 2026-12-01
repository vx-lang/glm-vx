#!/bin/bash
# On the H200 (glm-h200-1gpu, after jstep3.sh: env-8b95.sh, the toolchain, proxy4, repo-step3 with its gpu/build and
# step3-work with ResidentGLM's reference outputs): the follow-up to PR #78 (#71, step 3).
# Unpacks step3b.tgz (the step3-direct tree, without .git, builds and evidence) into ~/glm-h200/repo-step3b, reuses
# repo-step3's gpu/build when gpu/ is the same, builds host/build/glm_decode (9 kernels now called directly as Vx
# functions), then:
#   1. the bits again: glm_decode with ResidentGLM's decode_inputs table, short (16 tokens) and long (2100), 32
#      greedy tokens each, against step3-work's references: the same tokens and bit-identical logits;
#   2. the static check on this tree (with the direct kernels' code in the program against build.py's PTX);
#   3. the step time: 3 rounds, each case in both engines, the order alternating between rounds; each run 20 untimed
#      and 200 timed graph replays of one decode step (CUDA events), as host/decode/reference.py --time and
#      glm_decode --time do. One GPU, for diagnosis: not a served number.
# Results in ~/glm-h200/jstep3b.log and ~/glm-h200/step3b-work/.
set -u
D=$HOME/glm-h200; L=$D/jstep3b.log; cd $D; . $D/env-8b95.sh
command -v z3 > /dev/null || { echo "NO z3" >> $L; exit 1; }
R=$D/repo-step3b; W=$D/step3b-work; P=$D/proxy4; OLD=$D/repo-step3; REF=$D/step3-work
rm -rf $R $W && mkdir -p $R $W && tar -xzf $D/step3b.tgz -C $R
echo "start $(date -u +%T) vxc=$($VXC --version)" >> $L
cd $R
if [[ -d $OLD/gpu/build ]] && diff -rq -x build -x __pycache__ $OLD/gpu $R/gpu > /dev/null; then
  cp -a $OLD/gpu/build $R/gpu/build; echo "gpu/build: repo-step3's (gpu/ the same)" >> $L
else
  t0=$(date +%s); env -u PTXAS bash gpu/build.sh > $W/build-gpu.log 2>&1; echo "gpu build rc=$? $(( $(date +%s) - t0 ))s" >> $L
  t0=$(date +%s); env -u PTXAS bash gpu/spawn/build.sh > $W/build-spawn.log 2>&1; echo "spawn build rc=$? $(( $(date +%s) - t0 ))s" >> $L
fi
t0=$(date +%s); bash host/decode/build.sh > $W/build-host.log 2>&1; echo "host build rc=$? $(( $(date +%s) - t0 ))s :: $(tail -n 1 $W/build-host.log)" >> $L
# 1. The bits, against jstep3.sh's references (ResidentGLM: unchanged here).
for n in short long; do
  [[ -f $REF/py-$n/rope-py.bin ]] || { echo "no reference $REF/py-$n" >> $L; continue; }
  from=0; [[ $n == long ]] && from=2092
  cp $REF/$n.txt $W/
  mkdir -p $W/vx-$n
  t0=$(date +%s)
  host/build/glm_decode $P gpu/build $W/vx-$n --prompt $W/$n.txt --generate 32 --logits-from $from \
    --rope-table $REF/py-$n/rope-py.bin > $W/vx-$n.log 2>&1
  echo "vx $n rc=$? $(( $(date +%s) - t0 ))s :: $(tail -n 1 $W/vx-$n.log)" >> $L
  $PYTHON host/decode/check_decode.py --gpu --vx $W/vx-$n --py $REF/py-$n > $W/check-$n.log 2>&1
  echo "check $n rc=$? :: $(grep -E '^(tokens|logits|FAILED)' $W/check-$n.log | tr '\n' ' ')" >> $L
done
# 2. The static check.
$PYTHON host/decode/record_launches.py --checkpoint $P --layers 4 --max-tokens 4096 --out $W/launches-py.json > $W/record.log 2>&1
mkdir -p $W/dry && host/build/glm_decode $P gpu/build $W/dry --dry-run --positions 5,3000 > $W/dry.log 2>&1
$PYTHON host/decode/check_decode.py --static --trace $W/launches-py.json --dry $W/dry --checkpoint $P > $W/check-static.log 2>&1
echo "static rc=$? :: $(grep -E '^(direct|FAILED|static)' $W/check-static.log | tr '\n' ' ')" >> $L
# 3. The step time.
timed() {  # engine case round
  local e=$1 n=$2 r=$3 out=$W/time-$1-$2-r$3 t0
  mkdir -p $out; t0=$(date +%s)
  if [[ $e == py ]]; then
    $PYTHON host/decode/reference.py --checkpoint $P --layers 4 --prompt $W/$n.txt --generate 0 --logits-from 999999 \
      --time 20,200 --out $out > $out.log 2>&1
  else
    host/build/glm_decode $P gpu/build $out --prompt $W/$n.txt --generate 0 --logits-from 999999 --time 20,200 \
      --rope-table $REF/py-$n/rope-py.bin > $out.log 2>&1
  fi
  echo "time $e $n round $r rc=$? $(( $(date +%s) - t0 ))s :: $(grep -E 'graph replays' $out.log | tail -n 1)" >> $L
}
for r in 1 2 3; do
  for n in short long; do
    if (( r % 2 )); then timed py $n $r; timed vx $n $r; else timed vx $n $r; timed py $n $r; fi
  done
done
$PYTHON - "$W" >> $L 2>&1 <<'PY'
import statistics, sys
from pathlib import Path
w = Path(sys.argv[1])
print('step time (ms, one decode step = one graph replay; one GPU, for diagnosis, not a served number):')
for n in ('short', 'long'):
    for e in ('py', 'vx'):
        meds = []
        for r in (1, 2, 3):
            f = w / f'time-{e}-{n}-r{r}' / f'timing-{e}.txt'
            if f.exists():
                t = sorted(float(x) for x in f.read_text().split())
                meds.append(t[len(t) // 2])
                print(f'  {n:5} {e} round {r}: median {t[len(t) // 2]:.4f}, fastest {t[0]:.4f}, slowest {t[-1]:.4f} ({len(t)} replays)')
        if meds:
            print(f'  {n:5} {e}: median of the round medians {statistics.median(meds):.4f}')
PY
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.sm --format=csv,noheader >> $L
echo "JOB-DONE $(date -u +%T)" >> $L
