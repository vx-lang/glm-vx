#!/bin/bash
# After jvxup.sh: a450a22f9's build with the three kernels fixed (fp8_quant_rows and fp8_quant_groups convert with
# llvm.fptosi, rmsnorm_pair calls its row once), whose SASS is 8b95's again. d8f16, b16 and mtp3, alternating with
# 8b95's build, under nsys: the same bits as 8b95, and the kernels' times. One line of jfix.log a step. FIX-DONE last.
set -u
D=$HOME/vxup; L=$D/jfix.log; O=$D/out
cd $D
log() { echo "$*" >> $L; }
until grep -q JOB-DONE $D/jvxup.log; do sleep 10; done
log "start $(date -u +%T)"
rm -rf $D/build-a450fix && cp -a $D/repo-a450/gpu/build $D/build-a450fix && tar -xzf $D/fix.tar.gz -C $D/build-a450fix \
  || { log "FIX-DONE: overlay failed"; exit 1; }
log "overlay: $(tar -tzf $D/fix.tar.gz | grep -c ptx) ptx files"
FLAGS=(--prefill-rows 2048 --prefill-attention mla_tc --prefill-wk bf16 --prefill-embed device)
NSYS=$(command -v nsys || ls /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2> /dev/null | head -1)
args() {
  case $1 in
    d8f16) echo --prompt $D/p8k.txt --max-tokens 9216 --generate 64 --logits-from 0 "${FLAGS[@]}" --moe-mma f16 ;;
    b16)   echo --batch 16 --prompts $D/prompts16x8k.txt --max-tokens 9216 --generate 24 "${FLAGS[@]}" ;;
    mtp3)  echo --prompt $D/p8k.txt --max-tokens 9216 --generate 64 --mtp 3 "${FLAGS[@]}" ;;
  esac
}
run() {  # NAME TYPE TOOLCHAIN BUILD_DIR
  local n=$1 ty=$2 x=$3 b=$4; rm -rf $O/$n; mkdir -p $O/$n
  ( . $D/env-$x.sh
    timeout 900 $NSYS profile -o $O/$n/trace --force-overwrite true --cuda-graph-trace=node --trace=cuda \
      $D/repo-$x/host/build/glm_decode $D/proxy12 $b $O/$n $(args $ty) > $O/$n/log.txt 2>&1 ) || { log "$n FAILED: $(tail -n 2 $O/$n/log.txt)"; return 1; }
  $NSYS export --type sqlite --output $O/$n/trace.sqlite $O/$n/trace.nsys-rep > /dev/null 2>&1 && rm -f $O/$n/trace.nsys-rep
  python3 $D/kstats.py $O/$n/trace.sqlite '.' > $O/$n/kstats.txt && rm -f $O/$n/trace.sqlite
  log "$n ok: $(grep -E 'fp8_quant_rows |fp8_quant_groups |rmsnorm_pair ' $O/$n/kstats.txt | awk '{printf "%s %s ", substr($1, 8, 24), $3}')"
}
same() {  # A B FILE..
  local a=$1 b=$2 f; shift 2
  for f in "$@"; do if cmp -s $O/$a/$f $O/$b/$f; then log "  same $a/$b: $f"; else log "  DIFF $a/$b: $f"; fi; done
}
for rep in c d; do
  for ty in d8f16 b16 mtp3; do
    if [[ $rep == c ]]; then
      run $ty-a450fix-$rep $ty a450 $D/build-a450fix; run $ty-8b95-$rep $ty 8b95 $D/repo-8b95/gpu/build
    else
      run $ty-8b95-$rep $ty 8b95 $D/repo-8b95/gpu/build; run $ty-a450fix-$rep $ty a450 $D/build-a450fix
    fi
  done
done
same d8f16-8b95-a d8f16-a450fix-c tokens-vx.txt logits-vx.bin
same d8f16-8b95-a d8f16-a450fix-d tokens-vx.txt logits-vx.bin
same b16-8b95-a b16-a450fix-c tokens-batch-16.txt
same mtp3-8b95-a mtp3-a450fix-c tokens-mtp.txt
log "FIX-DONE $(date -u +%T)"
