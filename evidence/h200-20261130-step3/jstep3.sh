#!/bin/bash
# On the H200 (glm-h200-1gpu: env-8b95.sh, the toolchain and proxy4 from earlier jobs): #71 step 3, one GPU's
# decode step from Vx (host/glm_decode) against gpu/resident.py on the 4-layer FP8 proxy.
# Unpacks step3.tgz (the step3-decode worktree, without .git, builds and evidence) into ~/glm-h200/repo-step3,
# builds gpu/build and host/build/glm_decode there, then for a short prompt (16 tokens) and a long one (2100
# tokens: the indexer's top-k from position 2048) and 32 greedy tokens each:
#   - host/decode/reference.py: ResidentGLM (tp_serve.build_rank at one rank), one device_step a token;
#   - glm_decode with ResidentGLM's decode_inputs table (rope-py.bin): tokens and logits must be bit-identical;
#   - glm_decode with its own table (correctly rounded cos and sin): the tokens, and how far the logits are;
# and the static check (record_launches.py + glm_decode --dry-run). Results in ~/glm-h200/jstep3.log and
# ~/glm-h200/step3-work/.
set -u
D=$HOME/glm-h200; L=$D/jstep3.log; cd $D; . $D/env-8b95.sh
command -v z3 > /dev/null || { echo "NO z3" >> $L; exit 1; }
if [[ -z ${VX_NCCL_LIB:-} ]] && ! ldconfig -p 2>/dev/null | grep -q 'libnccl\.so\.2 '; then
  nccl=$($PYTHON -c 'import nvidia.nccl, pathlib; print(pathlib.Path(nvidia.nccl.__path__[0]) / "lib" / "libnccl.so.2")' 2>/dev/null || true)
  if [[ -n $nccl && -f $nccl ]]; then export VX_NCCL_LIB=$nccl; fi
fi
R=$D/repo-step3; W=$D/step3-work; P=$D/proxy4
rm -rf $R $W && mkdir -p $R $W && tar -xzf $D/step3.tgz -C $R
echo "start $(date -u +%T) vxc=$($VXC --version) VX_NCCL_LIB=${VX_NCCL_LIB:-system}" >> $L
cd $R
t0=$(date +%s); env -u PTXAS bash gpu/build.sh > $W/build-gpu.log 2>&1; echo "gpu build rc=$? $(( $(date +%s) - t0 ))s" >> $L
t0=$(date +%s); env -u PTXAS bash gpu/spawn/build.sh > $W/build-spawn.log 2>&1; echo "spawn build rc=$? $(( $(date +%s) - t0 ))s" >> $L
t0=$(date +%s); bash host/decode/build.sh > $W/build-host.log 2>&1; echo "host build rc=$? $(( $(date +%s) - t0 ))s :: $(tail -n 1 $W/build-host.log)" >> $L
# The prompts: decimal token ids.
$PYTHON -c "print(' '.join(str(t) for t in [151331, 151333, 9707, 11, 1879, 374, 264, 1273, 315, 279, 16, 3135, 13, 2014, 25, 220]))" > $W/short.txt
$PYTHON -c "print(' '.join(str((i * 7919 + 13) % 150000 + 100) for i in range(2100)))" > $W/long.txt
run() {  # name prompt logits_from
  local n=$1 prompt=$2 from=$3 t0
  t0=$(date +%s)
  $PYTHON host/decode/reference.py --checkpoint $P --layers 4 --prompt $W/$prompt --generate 32 --logits-from $from \
    --out $W/py-$n > $W/py-$n.log 2>&1
  echo "python $n rc=$? $(( $(date +%s) - t0 ))s :: $(tail -n 1 $W/py-$n.log)" >> $L
  mkdir -p $W/vx-$n-pyrope $W/vx-$n-own
  t0=$(date +%s)
  host/build/glm_decode $P gpu/build $W/vx-$n-pyrope --prompt $W/$prompt --generate 32 --logits-from $from \
    --rope-table $W/py-$n/rope-py.bin > $W/vx-$n-pyrope.log 2>&1
  echo "vx $n (Python's table) rc=$? $(( $(date +%s) - t0 ))s :: $(tail -n 1 $W/vx-$n-pyrope.log)" >> $L
  $PYTHON host/decode/check_decode.py --gpu --vx $W/vx-$n-pyrope --py $W/py-$n > $W/check-$n-pyrope.log 2>&1
  echo "check $n (Python's table) rc=$? :: $(grep -E '^(tokens|logits|FAILED)' $W/check-$n-pyrope.log | tr '\n' ' ')" >> $L
  t0=$(date +%s)
  host/build/glm_decode $P gpu/build $W/vx-$n-own --prompt $W/$prompt --generate 32 --logits-from $from \
    > $W/vx-$n-own.log 2>&1
  echo "vx $n (own table) rc=$? $(( $(date +%s) - t0 ))s :: $(tail -n 1 $W/vx-$n-own.log)" >> $L
  $PYTHON host/decode/check_decode.py --gpu --vx $W/vx-$n-own --py $W/py-$n > $W/check-$n-own.log 2>&1
  echo "check $n (own table) rc=$? :: $(grep -E '^(tokens|logits|FAILED)' $W/check-$n-own.log | tr '\n' ' ')" >> $L
}
run short short.txt 0
run long long.txt 2092
# The static check on this tree too.
$PYTHON host/decode/record_launches.py --checkpoint $P --layers 4 --max-tokens 4096 --out $W/launches-py.json > $W/record.log 2>&1
mkdir -p $W/dry && host/build/glm_decode $P gpu/build $W/dry --dry-run --positions 5,3000 > $W/dry.log 2>&1
$PYTHON host/decode/check_decode.py --static --trace $W/launches-py.json --dry $W/dry --checkpoint $P > $W/check-static.log 2>&1
echo "static rc=$? :: $(tail -n 1 $W/check-static.log)" >> $L
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> $L
echo "JOB-DONE $(date -u +%T)" >> $L
