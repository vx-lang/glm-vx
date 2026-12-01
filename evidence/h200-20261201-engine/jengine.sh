#!/bin/bash
# On the GPU box (after setup.sh): #71 steps 5 and 6's GPU check of branch vx-engine. The same HTTP requests to the
# Python engine (server.py --backend vx-gpu-resident --front, the README's options) and to glm-vx-serve, on the
# 4-layer FP8 proxy, at 8 ranks then 1: host/serve/compare_serve.py wants the same token ids for every request
# (greedy, streamed, sampled). One server at a time. Each line of ~/glm-h200/jengine.log is one result.
set -u
D=$HOME/glm-h200; L=$D/jengine.log; cd $D; . $D/env-8b95.sh
if [[ -z ${VX_NCCL_LIB:-} ]] && ! ldconfig -p 2>/dev/null | grep -q 'libnccl\.so\.2 '; then
  nccl=$($PYTHON -c 'import nvidia.nccl, pathlib; print(pathlib.Path(nvidia.nccl.__path__[0]) / "lib" / "libnccl.so.2")' 2>/dev/null || true)
  [[ -n $nccl && -f $nccl ]] && export VX_NCCL_LIB=$nccl
fi
R=$D/repo; W=$D/engine-work; P=$D/proxy4; TOK=$D/glm-tokenizer/tokenizer.json
mkdir -p $W; cd $R
echo "start $(date -u +%T) vxc=$($VXC --version) gpus=$(nvidia-smi -L | wc -l)" >> $L
if [[ ! -f $P/proxy.json ]]; then
  ( t0=$(date +%s); $PYTHON -m validation.write_proxy --output $P --tokenizer-dir $D/glm-tokenizer --format fp8 --layers 4 \
      > $W/write-proxy.log 2>&1; echo "proxy rc=$? $(( $(date +%s) - t0 ))s" >> $L ) &
  proxy_pid=$!
else proxy_pid=; fi
for b in gpu/build.sh gpu/spawn/build.sh gpu/spawn/fp8_gemm/build.sh front/build.sh host/serve/build.sh; do
  grep -q "^$b rc=0 " $L && continue   # done before a preemption
  t0=$(date +%s); env -u PTXAS bash $b > $W/build-$(echo $b | tr / -).log 2>&1
  echo "$b rc=$? $(( $(date +%s) - t0 ))s" >> $L
done
[[ -n $proxy_pid ]] && wait $proxy_pid
OPTS=(--tp-option moe_down2=true --tp-option fuse_router=true --tp-option device_decode=true --tp-option moe_mma=true
      --tp-option fuse_mla_q=true --tp-option topk_bitmap=true --tp-option prefill_rows=2048
      --tp-option 'prefill_gemm="cublaslt"' --tp-option 'prefill_sum="nccl"' --tp-option 'prefill_moe="grouped"'
      --tp-option 'prefill_attention="mha_tc"')
LIMITS=(--max-context 4096 --token-budget 4200 --prefill-chunk 2048)
up() {  # PORT LOG PID: wait until the port listens (the model loaded), or the server died
  for _ in $(seq 1800); do
    grep -q '"listening"' $2 && ss -ltn | grep -q ":$1 " && return 0
    kill -0 $3 2>/dev/null || return 1
    sleep 1
  done; return 1
}
check() {  # NAME RANKS
  local n=$1 tp=$2 pyp=8101 vxp=8102
  grep -q "^$n compare rc=0 " $L && return   # done before a preemption
  T="timeout -k 30 3600"
  $T $PYTHON -m glm_vx.server --backend vx-gpu-resident --checkpoint $P --tp $tp "${LIMITS[@]}" "${OPTS[@]}" \
     --front front/build/glm-vx-front --tokenizer $TOK --port $pyp > $W/py-$n.log 2>&1 &
  local pypid=$!
  up $pyp $W/py-$n.log $pypid || { echo "$n: the Python engine did not start" >> $L; kill $pypid; return; }
  $PYTHON host/serve/compare_serve.py --py $pyp --vx $pyp --prompt $W/short.txt --prompt $W/long.txt --out $W/self-$n \
     > /dev/null 2>&1   # warm-up and the Python replies on their own
  $T host/build/glm-vx-serve --checkpoint $P --build gpu/build "${LIMITS[@]}" --prefill-rows 2048 --tp $tp \
     --front front/build/glm-vx-front --tokenizer $TOK --port $vxp > $W/vx-$n.log 2>&1 &
  local vxpid=$!
  if up $vxp $W/vx-$n.log $vxpid; then
    $PYTHON host/serve/compare_serve.py --py $pyp --vx $vxp --prompt $W/short.txt --prompt $W/long.txt --out $W/cmp-$n \
       > $W/compare-$n.log 2>&1
    echo "$n compare rc=$? :: $(tail -n 1 $W/compare-$n.log)" >> $L
    curl -s http://127.0.0.1:$vxp/health > $W/health-$n.json
  else
    echo "$n: glm-vx-serve did not start :: $(tail -n 3 $W/vx-$n.log | tr '\n' ' ')" >> $L
  fi
  kill $vxpid $pypid 2>/dev/null; wait $vxpid $pypid 2>/dev/null
  sleep 5
}
cp $D/short.txt $D/long.txt $W/ 2>/dev/null
check tp8 8
check tp1 1
echo "JOB-DONE $(date -u +%T)" >> $L
