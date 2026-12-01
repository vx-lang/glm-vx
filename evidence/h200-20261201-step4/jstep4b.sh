#!/bin/bash
# On glm-h200-8gpu after jstep4.sh: the N-rank checks again with the fix in ~/glm-h200/repo2 (vx-tp + direct calls only
# on GPU 0: Vx 8b95's runtime launches a spawn function on GPU 0 only, so ranks 1..N-1 died with
# CUDA_ERROR_INVALID_HANDLE in decode_inputs). Python's side is unchanged, so its outputs from jstep4.sh
# (step4-work/py-*) are reused. Then two one-GPU checks with repo2's program (direct calls still on at GPU 0).
set -u
D=$HOME/glm-h200; L=$D/jstep4b.log; cd $D; . $D/env-8b95.sh
R=$D/repo2; W=$D/step4-work; P=$D/proxy4
grep -q 'host2 build rc=0' $D/build-host2.log || { echo "NO BUILD in repo2" >> $L; echo "JOB-DONE $(date -u +%T)" >> $L; exit 1; }
echo "start $(date -u +%T) repo2 = vx-tp + direct calls on GPU 0 only" >> $L
cd $R
T="timeout -k 30 1800"
check() {  # NAME PROMPT ROWS FROM RANKS
  local n=$1 prompt=$2 rows=$3 from=$4 ranks=$5 t0 extra=() py=$W/py-$1 vx=$W/vx2-$1
  [[ $rows -gt 0 ]] && extra=(--prefill-rows $rows)
  [[ -f $py/tokens-py.txt ]] || { echo "$n: no Python outputs in $py" >> $L; return; }
  t0=$(date +%s)
  if [[ $ranks -eq 1 ]]; then
    mkdir -p $vx
    $T host/build/glm_decode $P gpu/build $vx --prompt $W/$prompt --generate 32 --logits-from $from "${extra[@]}" \
      > $vx.log 2>&1
  else
    $T bash host/decode/ranks.sh $ranks $P gpu/build $vx --prompt $W/$prompt --generate 32 --logits-from $from \
      "${extra[@]}" > $vx.log 2>&1
  fi
  echo "$n vx rc=$? $(( $(date +%s) - t0 ))s :: $(tail -n 1 $vx.log)" >> $L
  $PYTHON host/decode/check_decode.py --gpu --vx $vx --py $py --ranks $ranks > $W/check2-$n.log 2>&1
  echo "$n CHECK rc=$? :: $(grep -E '^(ranks|tokens|logits|FAILED)' $W/check2-$n.log | tr '\n' ' ')" >> $L
}
check t8-decode-short short.txt 0 0 8
check t8-prefill-long-2048 long.txt 2048 0 8
check t2-decode-short short.txt 0 0 2
check t8-decode-long long.txt 0 2092 8
check t8-prefill-short-4 short.txt 4 0 8
check 1-decode-short short.txt 0 0 1
check 1-prefill-long-2048 long.txt 2048 0 1
echo "JOB-DONE $(date -u +%T)" >> $L
