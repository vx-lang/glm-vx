#!/bin/bash
# Kernel by kernel: every served kernel whose source had hand-written PTX, timed as its PTX version and as its Vx
# version, on one H200 (glm-h200-1gpu), in the 12-layer proxy of one GLM-5.3 TP8 rank (random weights, + MTP layer).
# Three kernel builds of glm-vx main 9f2a8b7, all by Vx 8b955de6e on the dev box (scratchpad kab/):
#   allptx  each converted kernel back to its hand-written PTX (index_scores_mma_hist_at, index_scores_chunk_at,
#           index_q_bf16_at, sm90.vx's barrier/TMA helpers and the wgmma of the FP8 GEMMs; match.any/popc)
#   main    glm-vx main as it is
#   allvx   each kernel that keeps PTX on main as Vx (hist_rows/slots warp bodies as ops, %laneid as an op,
#           mbarrier.init as an op, fp8_moe_vxmm16_down_at's routing in plain Vx)
# Each run under nsys (--cuda-graph-trace=node): every kernel's launches and median time (kstats.py '.'), and the
# outputs (tokens, logits) compared across the three builds: they must be the same bits.
#   d8f16   an 8k prompt (prefill, 2048-row chunks) + 64 greedy steps, --moe-mma f16 (fp8_moe_mma16_down_at)
#   d8vx16  the same, --moe-mma vx16 (fp8_moe_vxmm16_down_at)
#   d30f16  a 30k prompt + 64 steps (the indexer at a longer context)
#   b16     --batch 16, 16 prompts of 8k, 24 steps (the batched kernels)
#   mtp3    an 8k prompt + 64 tokens with --mtp 3 (the MTP verify step's kernels)
# Then the MoE down microbenchmark (L2 flushed before each launch) on main's and allvx's moe_mma builds.
# Twice each (a, b), alternating the build order. One line of jkab.log a step; FAIL lines for differences in
# bits. JOB-DONE last.
set -u
D=$HOME/kab; L=$D/jkab.log; O=$D/out; R=$D/repo
cd $D; mkdir -p $O
log() { echo "$*" >> $L; }
cur=
trap 'log "SIGTERM at $(date -u +%T) during ${cur:-setup}"; pkill -9 -x glm_decode; exit 143' TERM
step() {
  local n=$1; shift; cur=$n
  [[ -e $O/.done-$n ]] && return 0
  local t0=$(date +%s); "$@" > $O/$n.log 2>&1; local rc=$?
  log "$n rc=$rc $(( $(date +%s) - t0 ))s :: $(tail -n 1 $O/$n.log | cut -c1-300)"
  [[ $rc == 0 ]] && touch $O/.done-$n; return $rc
}
idle() { local t=$SECONDS; until [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; do (( SECONDS - t > 300 )) && break; sleep 3; done; }
log "start $(date -u +%T) jkab on $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
step setup bash $D/setup-kab.sh
[[ -e $O/.done-setup ]] || { log "JOB-DONE $(date -u +%T): setup failed"; exit 1; }
. $D/env-8b95.sh
proxy() { rm -rf $D/proxy; PYTHONPATH=$R $PYTHON $D/write_rank_proxy.py --output $D/proxy --layers 12 --mtp > /dev/null && du -sh $D/proxy; }
build() {
  cd $R || return 1
  PYTHONPATH=$R env -u PTXAS bash host/decode/build.sh > $O/build-decode.log 2>&1 || { tail -n 5 $O/build-decode.log; return 1; }
  rm -rf gpu/build-allptx gpu/build-main gpu/build-allvx && tar -xzf $D/builds.tar.gz -C gpu || return 1
  for b in allptx main allvx; do echo "build-$b: $(find gpu/build-$b -name '*.ptx' | wc -l) ptx"; done
  ls -la host/build/glm_decode
}
step proxy12 proxy
step build build
[[ -e $O/.done-proxy12 && -e $O/.done-build ]] || { log "JOB-DONE $(date -u +%T): proxy or build failed"; exit 1; }
head -n 1 $D/prompts16x8k.txt > $D/p8k.txt
FLAGS=(--prefill-rows 2048 --prefill-attention mla_tc --prefill-wk bf16 --prefill-embed device)
NSYS=$(command -v nsys || ls /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2> /dev/null | head -1)
[[ -n $NSYS ]] || { log "JOB-DONE $(date -u +%T): no nsys"; exit 1; }
args() {  # TYPE: glm_decode's arguments after MODEL BUILD OUT
  case $1 in
    d8f16)  echo --prompt $D/p8k.txt --max-tokens 9216 --generate 64 --logits-from 0 "${FLAGS[@]}" --moe-mma f16 ;;
    d8vx16) echo --prompt $D/p8k.txt --max-tokens 9216 --generate 64 --logits-from 0 "${FLAGS[@]}" --moe-mma vx16 ;;
    d30f16) echo --prompt $D/p30k.txt --max-tokens 30720 --generate 64 --logits-from 0 "${FLAGS[@]}" --moe-mma f16 ;;
    b16)    echo --batch 16 --prompts $D/prompts16x8k.txt --max-tokens 9216 --generate 24 "${FLAGS[@]}" ;;
    mtp3)   echo --prompt $D/p8k.txt --max-tokens 9216 --generate 64 --mtp 3 "${FLAGS[@]}" ;;
  esac
}
run() {  # NAME TYPE BUILD: one nsys run; kstats of every kernel
  local n=$1 ty=$2 b=$3; rm -rf $O/$n; mkdir -p $O/$n
  timeout 1500 $NSYS profile -o $O/$n/trace --force-overwrite true --cuda-graph-trace=node --trace=cuda \
    $R/host/build/glm_decode $D/proxy $R/gpu/build-$b $O/$n $(args $ty) > $O/$n/log.txt 2>&1 || { tail -n 5 $O/$n/log.txt; return 1; }
  $NSYS export --type sqlite --output $O/$n/trace.sqlite $O/$n/trace.nsys-rep > /dev/null 2>&1 || return 1
  rm -f $O/$n/trace.nsys-rep
  python3 $D/kstats.py $O/$n/trace.sqlite '.' > $O/$n/kstats.txt || return 1
  rm -f $O/$n/trace.sqlite
  echo "$(wc -l < $O/$n/kstats.txt) kernels; $(grep -E 'mma_hist|chunk_at|q_bf16|grouped|moe_(mma|vxmm)16_down' $O/$n/kstats.txt | awk '{printf "%s %s ", substr($1, 1, 40), $3}')"
}
same() {  # LABEL A B FILE..: the files byte for byte
  local label=$1 a=$2 b=$3 f; shift 3
  for f in "$@"; do
    if cmp -s $O/$a/$f $O/$b/$f; then log "  same $label: $f"; else log "  FAIL $label: $f $(cmp $O/$a/$f $O/$b/$f 2>&1 | head -1)"; fi
  done
}
outs() { case $1 in d8f16|d8vx16|d30f16) echo tokens-vx.txt logits-vx.bin ;; b16) echo tokens-batch-16.txt ;; mtp3) echo tokens-mtp.txt ;; esac; }
for rep in a b; do
  if [[ $rep == a ]]; then order="allptx main allvx"; else order="allvx main allptx"; fi
  for ty in d8f16 d8vx16 d30f16 b16 mtp3; do
    for b in $order; do idle; step $ty-$b-$rep run $ty-$b-$rep $ty $b; done
    if [[ $rep == a ]]; then
      for b in allptx allvx; do same "$ty main/$b" $ty-main-a $ty-$b-a $(outs $ty); done
    fi
  done
done
same "d8f16 repeat (main)" d8f16-main-a d8f16-main-b tokens-vx.txt logits-vx.bin
# The MoE down microbenchmark: fp8_moe_mma16_down_at against fp8_moe_vxmm16_down_at, its routing PTX (main) or plain Vx
# (allvx); one decode step's shapes at TP8, random FP8 weights, L2 flushed before each launch, 3 rounds of 50.
mb() {  # BUILD
  cd $R && PYTHONPATH=$R $PYTHON docs/benchmarks/2026-11-20-h200-moe-down/moe_down_bench.py --ptx $R/gpu/build-$1/spawn/moe_mma \
    --rounds 3 --repeats 50 --output $O/mb-$1-$rep.json > /dev/null && $PYTHON - $O/mb-$1-$rep.json <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"mma16 {r['us']['mma16']:.2f} us, vxmm16 {r['us']['vxmm16']:.2f} us, vxmm16/mma16 {r['us']['vxmm16'] / r['us']['mma16']:.3f}")
EOF
}
mkdir -p $R/gpu/build/spawn && cp $R/gpu/build-main/spawn/copy.ptx $R/gpu/build-main/spawn/copy.json $R/gpu/build/spawn/  # the bench's L2 flush
for rep in a b; do
  for b in main allvx; do idle; step mb-$b-$rep mb $b; done
done
cur=end; sync
log "JOB-DONE $(date -u +%T): $(ls -a $O | grep -c '^\.done-') steps done, $(grep -c FAIL $L) FAILs"
