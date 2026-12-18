#!/bin/bash
# The Vx upgrade check (2026-12-18), on one H200: glm-vx main built by Vx 8b955de6e (the pin until now) and by Vx
# main a450a22f9 (the new pin). The kernels (PTX + manifests) are the dev box's builds, ptxas 13.1; the host
# programs are built here with each toolchain. The a450a22f9 bundle is built here first (vxc must link this box's
# glibc, scripts/pod_build_bundle.sh).
#  1. glm_decode in the 12-layer proxy of one GLM-5.3 TP8 rank (random weights + MTP layer): d8f16 d8vx16 d30f16
#     b16 mtp3, each build twice under nsys. The tokens and logits must be the same bits; every kernel's median.
#  2. glm-vx-serve --tp 1 on the 4-layer FP8 proxy through glm-vx-front: both builds serve at once, and
#     host/serve/compare_serve.py sends both the same requests (greedy, streamed, sampled): the same tokens.
#  3. The hardware tests with a450a22f9 (kernels built here, so their host libraries link this box's glibc).
# One line of jvxup.log a step; FAIL or DIFF lines for differences. JOB-DONE last.
set -u
D=$HOME/vxup; L=$D/jvxup.log; O=$D/out
cd $D; mkdir -p $O
log() { echo "$*" >> $L; }
cur=
trap 'log "SIGTERM at $(date -u +%T) during ${cur:-setup}"; pkill -9 -x glm_decode; pkill -9 -f host/build/glm-vx-serve; exit 143' TERM
step() {
  local n=$1; shift; cur=$n
  [[ -e $O/.done-$n ]] && return 0
  local t0=$(date +%s); "$@" > $O/$n.log 2>&1; local rc=$?
  log "$n rc=$rc $(( $(date +%s) - t0 ))s :: $(tail -n 1 $O/$n.log | cut -c1-300)"
  [[ $rc == 0 ]] && touch $O/.done-$n; return $rc
}
idle() { local t=$SECONDS; until [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; do (( SECONDS - t > 300 )) && break; sleep 3; done; }
log "start $(date -u +%T) jvxup on $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
step setup bash $D/setup-vxup.sh
[[ -e $O/.done-setup ]] || { log "JOB-DONE $(date -u +%T): setup failed"; exit 1; }
. $D/env-8b95.sh

bundle() {  # the a450a22f9 toolchain bundle, restored to vxtc-a450, and env-a450.sh
  sudo APT=1 bash $D/repo/scripts/pod_build_bundle.sh $D/vx-src-a450a22f9.tar.gz $D/vx-toolchain-8b955de6e.tar.zst \
    $D/bundle > $O/bundle-build.log 2>&1 || { tail -n 5 $O/bundle-build.log; return 1; }
  sudo bash $D/repo/scripts/pod_restore.sh $D/bundle/vx-toolchain-a450a22f9.tar.zst $D/vxtc-a450 > $O/bundle-restore.log 2>&1 \
    || { tail -n 3 $O/bundle-restore.log; return 1; }
  sudo chown -R "$USER": $D/vxtc-a450 $D/bundle
  cat > $D/env-a450.sh <<X
. $D/vxtc-a450/env.sh
export PATH=$D/venv/bin:/usr/local/cuda/bin:\$PATH
export PYTHON=$D/venv/bin/python OMP_NUM_THREADS=8
export VX_RUNTIME_DIR=$D/vxtc-a450/lib VX_SHIMS_DIR=$D/vxtc-a450/lib VX_DISPATCH_LIB=$D/vxtc-a450/lib/libvx_cuda_dispatch.so
X
  ( . $D/env-a450.sh; echo "vxc $($VXC --version); $(grep 'glibc needed' $O/bundle-build.log)" )
}
proxies() {
  rm -rf $D/proxy12 $D/proxy4
  PYTHONPATH=$D/repo $PYTHON $D/write_rank_proxy.py --output $D/proxy12 --layers 12 --mtp > /dev/null || return 1
  ( cd $D/repo && $PYTHON -m validation.write_proxy --output $D/proxy4 --tokenizer-dir $D/glm-tokenizer --format fp8 \
      --layers 4 > /dev/null ) || return 1
  du -sh $D/proxy12 $D/proxy4 | tr '\n' ' '
}
copies() {  # X: repo-X (glm_decode) and repo-X-s (glm-vx-serve, glm-vx-front), each with the dev box's kernels
  local x=$1 c
  for c in repo-$x repo-$x-s; do
    [[ -f $D/$c/gpu/build/kernels.ptx ]] && continue
    rm -rf $D/$c && cp -a $D/repo $D/$c && mkdir -p $D/$c/gpu/build && tar -xzf $D/build-$x.tar.gz -C $D/$c/gpu/build || return 1
  done
}
decode() {  # X
  ( . $D/env-$1.sh; cd $D/repo-$1 && PYTHONPATH=$PWD env -u PTXAS bash host/decode/build.sh ) || return 1
  ls -la $D/repo-$1/host/build/glm_decode | awk '{print $5}'
}
serve() {  # X
  ( . $D/env-$1.sh; cd $D/repo-$1-s && PYTHONPATH=$PWD env -u PTXAS bash host/serve/build.sh && bash front/build.sh ) || return 1
  ls -la $D/repo-$1-s/host/build/glm-vx-serve $D/repo-$1-s/front/build/glm-vx-front | awk '{printf "%s ", $5}'
  grep -c 'trusted code:' $D/repo-$1-s/host/build/glm-vx-serve-audit.txt
}
hwbuild() {  # the a450a22f9 kernels built here, for the hardware tests; their PTX against the dev box's
  [[ -f $D/repo-hw/README.md ]] || cp -a $D/repo $D/repo-hw || return 1
  ( . $D/env-a450.sh; cd $D/repo-hw && export PYTHONPATH=$PWD && bash gpu/build.sh && bash gpu/spawn/build.sh \
      && bash gpu/spawn/fp8_gemm/build.sh && bash kernels/build.sh ) || return 1
  ( cd $D/repo-hw/gpu/build && find . -name '*.ptx' | sort | xargs sha256sum ) > $O/ptx-box-a450.sha
  ( cd $D/repo-a450/gpu/build && find . -name '*.ptx' | sort | xargs sha256sum ) > $O/ptx-dev-a450.sha
  echo "ptx built here: $(wc -l < $O/ptx-box-a450.sha), differing from the dev box's: $(diff $O/ptx-dev-a450.sha $O/ptx-box-a450.sha | grep -c '^>')"
}
step copies-8b95 copies 8b95
step copies-a450 copies a450
( step bundle bundle ) &
bundle_pid=$!
( step proxies proxies ) &
proxy_pid=$!
( step decode-8b95 decode 8b95 ) &
d8=$!
step serve-8b95 serve 8b95
wait $d8 $bundle_pid
[[ -e $O/.done-bundle ]] || { log "JOB-DONE $(date -u +%T): the a450a22f9 bundle failed"; exit 1; }
( step decode-a450 decode a450 ) &
dc=$!
( step serve-a450 serve a450 ) &
sc=$!
step hwbuild hwbuild
wait $dc $sc $proxy_pid
for s in proxies decode-8b95 serve-8b95 decode-a450 serve-a450; do
  [[ -e $O/.done-$s ]] || { log "JOB-DONE $(date -u +%T): $s failed"; exit 1; }
done

# 1. glm_decode, both builds, under nsys.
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
  local n=$1 ty=$2 x=$3; rm -rf $O/$n; mkdir -p $O/$n
  ( . $D/env-$x.sh
    timeout 1500 $NSYS profile -o $O/$n/trace --force-overwrite true --cuda-graph-trace=node --trace=cuda \
      $D/repo-$x/host/build/glm_decode $D/proxy12 $D/repo-$x/gpu/build $O/$n $(args $ty) > $O/$n/log.txt 2>&1 ) \
    || { tail -n 5 $O/$n/log.txt; return 1; }
  $NSYS export --type sqlite --output $O/$n/trace.sqlite $O/$n/trace.nsys-rep > /dev/null 2>&1 || return 1
  rm -f $O/$n/trace.nsys-rep
  python3 $D/kstats.py $O/$n/trace.sqlite '.' > $O/$n/kstats.txt || return 1
  rm -f $O/$n/trace.sqlite
  echo "$(wc -l < $O/$n/kstats.txt) kernels; $(grep -E 'mma_hist|chunk_at|q_bf16|grouped|moe_(mma|vxmm)16_down' $O/$n/kstats.txt | awk '{printf "%s %s ", substr($1, 1, 40), $3}')"
}
same() {  # LABEL A B FILE..: the files byte for byte
  local label=$1 a=$2 b=$3 f; shift 3
  for f in "$@"; do
    if cmp -s $O/$a/$f $O/$b/$f; then log "  same $label: $f"; else log "  DIFF $label: $f $(cmp $O/$a/$f $O/$b/$f 2>&1 | head -1)"; fi
  done
}
outs() { case $1 in d8f16|d8vx16|d30f16) echo tokens-vx.txt logits-vx.bin ;; b16) echo tokens-batch-16.txt ;; mtp3) echo tokens-mtp.txt ;; esac; }
for rep in a b; do
  if [[ $rep == a ]]; then order="8b95 a450"; else order="a450 8b95"; fi
  for ty in d8f16 d8vx16 d30f16 b16 mtp3; do
    for x in $order; do idle; step $ty-$x-$rep run $ty-$x-$rep $ty $x; done
    same "$ty 8b95/a450 ($rep)" $ty-8b95-$rep $ty-a450-$rep $(outs $ty)
  done
done
same "d8f16 repeat (a450)" d8f16-a450-a d8f16-a450-b tokens-vx.txt logits-vx.bin

# 2. glm-vx-serve --tp 1 on the 4-layer proxy, both builds at once; compare_serve.py's --py is 8b95, --vx a450.
up() {  # PORT LOG PID: wait until the port listens (the model loaded), or the server died
  for _ in $(seq 900); do
    grep -q '"listening"' $2 && ss -ltn | grep -q ":$1 " && return 0
    kill -0 $3 2> /dev/null || return 1
    sleep 1
  done; return 1
}
servecheck() {
  local W=$O/serve; mkdir -p $W; cp $D/short.txt $D/long.txt $W/
  local pids=() x port
  for x in 8b95 a450; do
    port=$([[ $x == 8b95 ]] && echo 8101 || echo 8102)
    ( . $D/env-$x.sh; cd $D/repo-$x-s && exec timeout -k 30 1800 host/build/glm-vx-serve --checkpoint $D/proxy4 \
        --build gpu/build --max-context 4096 --token-budget 4200 --prefill-chunk 2048 --prefill-rows 2048 --tp 1 \
        --front front/build/glm-vx-front --tokenizer $D/glm-tokenizer/tokenizer.json --port $port ) > $W/serve-$x.log 2>&1 &
    pids+=($!)
  done
  up 8101 $W/serve-8b95.log ${pids[0]} || { echo "8b95 server did not start: $(tail -n 3 $W/serve-8b95.log | tr '\n' ' ')"; kill ${pids[@]}; return 1; }
  up 8102 $W/serve-a450.log ${pids[1]} || { echo "a450 server did not start: $(tail -n 3 $W/serve-a450.log | tr '\n' ' ')"; kill ${pids[@]}; return 1; }
  ( cd $D/repo-a450-s && $PYTHON host/serve/compare_serve.py --py 8101 --vx 8102 --prompt $W/short.txt --prompt $W/long.txt \
      --out $W/cmp > $W/compare.log 2>&1 ); local rc=$?
  curl -s http://127.0.0.1:8101/health > $W/health-8b95.json; curl -s http://127.0.0.1:8102/health > $W/health-a450.json
  kill ${pids[@]} 2> /dev/null; wait ${pids[@]} 2> /dev/null
  cat $W/compare.log; return $rc
}
idle; step serve-compare servecheck

# 3. The hardware tests, a450a22f9 (the kernels built here).
hw() { ( . $D/env-a450.sh; cd $D/repo-hw && PYTHONPATH=$PWD $PYTHON -m pytest -q -rs -p no:cacheprovider "$@" ) | tail -n 15; }
if [[ -e $O/.done-hwbuild ]]; then
  idle; step hw-kernels hw gpu/test_hardware.py gpu/test_gemm_hardware.py gpu/test_index_scores_hardware.py \
    gpu/test_topk_hardware.py gpu/test_small_kernels_hardware.py gpu/test_cublaslt_hardware.py gpu/test_quant_hardware.py \
    gpu/test_spawn_hardware.py gpu/test_fp8_gemm_hardware.py gpu/test_fp8_gemm_grouped_hardware.py \
    gpu/test_index_chunk_hardware.py gpu/test_moe_mma_hardware.py
  idle; step hw-vx-host hw gpu/test_spawn_vx_host.py gpu/test_spawn_vx_launch.py
  idle; step hw-vx-sync env VX_CUDA_SYNC=1 bash -c "$(declare -f hw); D=$D; hw gpu/test_spawn_vx_launch.py"
  idle; step hw-vx-graph hw -s gpu/test_spawn_vx_graph.py
else
  log "hardware tests skipped: hwbuild failed"
fi
cur=end; sync
log "JOB-DONE $(date -u +%T): $(ls -a $O | grep -c '^\.done-') steps done, $(grep -c 'DIFF\|FAIL' $L) DIFF/FAIL lines"
