#!/bin/bash
# On glm-h200-8gpu (8x H200, after setup.sh): #71 step 4's GPU check of branch vx-tp (36c0273) on the 4-layer FP8
# proxy (validation/write_proxy.py, seed 0: the dev box's static checks' model), and the one-GPU prefill check that
# vx-prefill (cece3d4) still owes. Each check runs the same prompt on both engines and compares them with
# host/decode/check_decode.py --gpu: the same token at every step, logits bit-identical (at N ranks: every rank's
# tokens the same, rank 0's vocabulary rows of the logits bit-identical).
#   one GPU: reference.py and glm_decode on GPU 0;
#   N ranks: reference.py --ranks N (gpu/tp_serve.start, one-shot sums) and host/decode/ranks.sh N (glm_decode
#            --rank r --ranks N, rank r on GPU r), one job after the other.
# Checks in value order; each line of ~/glm-h200/jstep4.log is one result. Outputs in ~/glm-h200/step4-work/.
set -u
D=$HOME/glm-h200; L=$D/jstep4.log; cd $D; . $D/env-8b95.sh
command -v z3 > /dev/null || { echo "NO z3" >> $L; exit 1; }
if [[ -z ${VX_NCCL_LIB:-} ]] && ! ldconfig -p 2>/dev/null | grep -q 'libnccl\.so\.2 '; then
  nccl=$($PYTHON -c 'import nvidia.nccl, pathlib; print(pathlib.Path(nvidia.nccl.__path__[0]) / "lib" / "libnccl.so.2")' 2>/dev/null || true)
  if [[ -n $nccl && -f $nccl ]]; then export VX_NCCL_LIB=$nccl; fi
fi
R=$D/repo; W=$D/step4-work; P=$D/proxy4
mkdir -p $W
echo "start $(date -u +%T) vxc=$($VXC --version) rev=$REPO_REV VX_NCCL_LIB=${VX_NCCL_LIB:-system}" >> $L
cd $R
# 0. The proxy, written while the kernels and the host program build.
if [[ ! -f $P/proxy.json ]]; then
  ( t0=$(date +%s); $PYTHON -m validation.write_proxy --output $P --tokenizer-dir $D/glm-tokenizer --format fp8 --layers 4 \
      > $W/write-proxy.log 2>&1; echo "proxy rc=$? $(( $(date +%s) - t0 ))s" >> $L ) &
  proxy_pid=$!
else
  proxy_pid=
fi
t0=$(date +%s); env -u PTXAS bash gpu/build.sh > $W/build-gpu.log 2>&1; echo "gpu build rc=$? $(( $(date +%s) - t0 ))s" >> $L
t0=$(date +%s); env -u PTXAS bash gpu/spawn/build.sh > $W/build-spawn.log 2>&1; echo "spawn build rc=$? $(( $(date +%s) - t0 ))s" >> $L
t0=$(date +%s); env -u PTXAS bash gpu/spawn/fp8_gemm/build.sh > $W/build-fp8_gemm.log 2>&1; echo "fp8_gemm build rc=$? $(( $(date +%s) - t0 ))s" >> $L
t0=$(date +%s); bash host/decode/build.sh > $W/build-host.log 2>&1; echo "host build rc=$? $(( $(date +%s) - t0 ))s :: $(tail -n 1 $W/build-host.log)" >> $L
[[ -n $proxy_pid ]] && wait $proxy_pid
$PYTHON - $P/proxy.json $D/proxy-dev.json >> $L 2>&1 <<'PY'
import json, sys
box, dev = (json.load(open(f))['files'] for f in sys.argv[1:])
shards = [n for n in dev if n.endswith('.safetensors')]
same = [n for n in shards if box.get(n, {}).get('sha256') == dev[n]['sha256']]
print(f'proxy: {len(same)} of {len(shards)} shards the same sha256 as the dev box\'s proxy4')
PY
[[ -x host/build/glm_decode && -f $P/proxy.json ]] || { echo "NO BUILD OR PROXY" >> $L; echo "JOB-DONE $(date -u +%T)" >> $L; exit 1; }
cp $D/short.txt $D/long.txt $W/
T="timeout -k 30 1800"

# check NAME PROMPT ROWS FROM RANKS: ROWS 0 = no prefill (every prompt token a decode step).
check() {
  local n=$1 prompt=$2 rows=$3 from=$4 ranks=$5 t0 extra=() py=$W/py-$1 vx=$W/vx-$1
  [[ $rows -gt 0 ]] && extra=(--prefill-rows $rows)
  t0=$(date +%s)
  $T $PYTHON host/decode/reference.py --checkpoint $P --layers 4 --prompt $W/$prompt --generate 32 --logits-from $from \
    --ranks $ranks "${extra[@]}" --out $py > $py.log 2>&1
  echo "$n python rc=$? $(( $(date +%s) - t0 ))s :: $(tail -n 1 $py.log)" >> $L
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
  $PYTHON host/decode/check_decode.py --gpu --vx $vx --py $py --ranks $ranks > $W/check-$n.log 2>&1
  echo "$n CHECK rc=$? :: $(grep -E '^(ranks|tokens|logits|FAILED)' $W/check-$n.log | tr '\n' ' ')" >> $L
}
check t8-decode-short short.txt 0 0 8
check 1-prefill-long-2048 long.txt 2048 0 1
check t8-prefill-long-2048 long.txt 2048 0 8
check 1-prefill-short-4 short.txt 4 0 1
check 1-prefill-long-512 long.txt 512 0 1
check t2-decode-short short.txt 0 0 2
check t8-decode-long long.txt 0 2092 8
check t8-prefill-short-4 short.txt 4 0 8
check 1-decode-short short.txt 0 0 1
check 1-decode-long long.txt 0 2092 1
nvidia-smi --query-gpu=index,name,driver_version,clocks.max.sm --format=csv,noheader > $W/gpus.txt
nvidia-smi topo -m > $W/topo.txt 2>&1
echo "JOB-DONE $(date -u +%T)" >> $L
