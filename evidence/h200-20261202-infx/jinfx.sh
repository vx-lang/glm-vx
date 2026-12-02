#!/bin/bash
# GLM-5.3 (block FP8) on 8x H200, --tp 8, glm-vx main (cabed44), measured as SemiAnalysis InferenceX measures its
# fixed-sequence points (inferencex-e2e/infx/bench/fixed_seq.py at InferenceX b4e8310398f2): its client
# (infx.bench_serving.benchmark_serving, backend vllm: /v1/completions streamed with include_usage, temperature 0,
# ignore_eos), random prompts with --random-range-ratio 0.8 (each length drawn from 0.8x to 1x its target),
# --request-rate inf, --num-prompts 10x and --num-warmups 2x the concurrency. One server at a time (the model fills
# the GPUs), in the order the budget should keep them:
#  A. The Python engine (server.py --backend vx-gpu-resident --front, the README's options): compare_serve.py's
#     10 requests (short.txt 16 tokens, long.txt 2,100: greedy, streamed, 3 sampled; 32 tokens each), replies kept.
#  B. glm-vx-serve (the README's command, but --max-context 65536 --token-budget 66560 for the long prompts):
#     the same 10 requests, compared with A's (cmp_offline.py); then the client at
#       1k/1k conc 1 (the README's W1, InferenceX's lengths)   8k/1k conc 1   8k/1k conc 4 (InferenceX's H200
#       sweep is 8k/1k at conc 4..64; glm-vx has no batched decode, so higher conc only adds queueing to TTFT)
#       32k/1k conc 1 (4 prompts, 1 warmup)   GSM8K 5-shot, 200 questions   64k/1k conc 1: ISL 63488 so that
#       prompt + output fits the 65,536 glm-vx takes (2 prompts, 1 warmup)
# Resumable: a step with a .done marker is skipped. One line of ~/glm-h200/jinfx.log a result.
set -u
D=$HOME/glm-h200; L=$D/jinfx.log; O=$D/bench-out; M=$D/GLM-5.3; cd $D; . $D/env-8b95.sh
mkdir -p $O/infx
export GLM_VX_TP_SPIN=0.05
if [[ -z ${VX_NCCL_LIB:-} ]] && ! ldconfig -p 2> /dev/null | grep -q 'libnccl\.so\.2 '; then
  nccl=$($PYTHON -c 'import nvidia.nccl, pathlib; print(pathlib.Path(nvidia.nccl.__path__[0]) / "lib" / "libnccl.so.2")' 2> /dev/null || true)
  [[ -n $nccl && -f $nccl ]] && export VX_NCCL_LIB=$nccl
fi
log() { echo "$*" >> $L; }
server= URL= model= cur=
idle() { until [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 5; done; sleep 10; }
stop() {
  [[ -n $server ]] || return 0
  kill -- -$server 2> /dev/null; for _ in $(seq 60); do kill -0 $server 2> /dev/null || break; sleep 2; done
  kill -9 -- -$server 2> /dev/null; server=
  pkill -9 -f "[g]lm-vx-serve --follower" 2> /dev/null; pkill -9 -f "[g]lm_vx.server --backend" 2> /dev/null
  idle; log "  stopped, GPUs idle $(date -u +%T)"
}
trap 'log "SIGTERM at $(date -u +%T) during ${cur:-setup}"; stop; exit 143' TERM
log "start $(date -u +%T) gpus=$(nvidia-smi -L | wc -l)"

# --- wait for the builds, the download, the client and #4443's check (the GPUs are its until then) -----------------
until grep -qE 'BUILDS-(OK|FAILED)' $D/builds.log 2> /dev/null; do sleep 20; done
grep -q BUILDS-OK $D/builds.log || { log "builds failed: $(tail -n 3 $D/builds.log | tr '\n' ' '); JOB-DONE"; exit 1; }
until grep -qE 'DL-OK|DL-FAILED' $D/dl.log 2> /dev/null; do sleep 20; done
grep -q DL-OK $D/dl.log || { log "download failed: $(tail -n 2 $D/dl.log | tr '\n' ' '); JOB-DONE"; exit 1; }
until grep -qE 'INFX-(OK|FAILED)' $D/infx-install.log 2> /dev/null; do sleep 10; done
grep -q INFX-OK $D/infx-install.log || { log "client venv failed: $(tail -n 1 $D/infx-install.log); JOB-DONE"; exit 1; }
until grep -q J4443-DONE $D/j4443.log 2> /dev/null || ! pgrep -f '[j]4443\.sh' > /dev/null; do sleep 10; done
log "ready $(date -u +%T): $(grep -E 'hf rc|DL-OK' $D/dl.log | tail -n 2 | tr '\n' ' ')"
if [[ ! -e $O/env.txt ]]; then
  { date -u; hostname; uname -r; nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.max.sm --format=csv
    echo "glm-vx main cabed44, Vx 8b955de6e; VX_NCCL_LIB=${VX_NCCL_LIB:-}"; echo "client: InferenceX b4e8310398f2 + infx-client.patch"
    $D/infx-venv/bin/python -c 'import transformers, aiohttp; print("transformers", transformers.__version__, "aiohttp", aiohttp.__version__)'
    nvidia-smi topo -m; } > $O/env.txt 2>&1
fi
cd $D/repo

# --- servers ----------------------------------------------------------------------------------------------------------
up() {  # URL LOG: wait until LOG has the "listening" line (printed after the weights load) and /health answers
  local t=$SECONDS
  until grep -q '"listening"' $2 && curl -sf -m 10 $1/health > /dev/null; do
    kill -0 $server 2> /dev/null || { log "  server exited: $(tail -n 4 $2 | tr '\n' ' ' | cut -c1-700)"; server=; return 1; }
    (( SECONDS - t > 3600 )) && { log "  server not up after an hour"; return 1; }
    sleep 5
  done
  model=$(curl -sf -m 10 $1/v1/models | python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])')
  log "  up after $(( SECONDS - t ))s $(date -u +%T), model id $model: $(grep -m1 preloaded $2 | cut -c1-200)"
}
OPTS=(--tp-option moe_down2=true --tp-option fuse_router=true --tp-option device_decode=true --tp-option moe_mma=true
      --tp-option fuse_mla_q=true --tp-option topk_bitmap=true --tp-option prefill_rows=2048
      --tp-option 'prefill_gemm="cublaslt"' --tp-option 'prefill_sum="nccl"' --tp-option 'prefill_moe="grouped"'
      --tp-option 'prefill_attention="mha_tc"')
py_serve() {
  idle; log "== A: the Python engine, $(date -u +%T)"
  setsid $PYTHON -m glm_vx.server --backend vx-gpu-resident --checkpoint $M --tp 8 --max-context 33280 --token-budget 34000 \
    --prefill-chunk 2048 "${OPTS[@]}" --front front/build/glm-vx-front --tokenizer $M/tokenizer.json --port 8101 \
    > $O/A-py-server.log 2>&1 < /dev/null &
  server=$! URL=http://127.0.0.1:8101; up $URL $O/A-py-server.log
}
vx_serve() {
  idle; log "== B: glm-vx-serve, $(date -u +%T)"
  setsid host/build/glm-vx-serve --checkpoint $M --build gpu/build --front front/build/glm-vx-front \
    --tokenizer $M/tokenizer.json --tp 8 --max-context 65536 --token-budget 66560 --prefill-chunk 2048 --prefill-rows 2048 \
    --port 8102 > $O/B-vx-server.log 2>&1 < /dev/null &
  server=$! URL=http://127.0.0.1:8102; up $URL $O/B-vx-server.log
}

# --- steps ------------------------------------------------------------------------------------------------------------
summary() {  # NAME: InferenceX's derived numbers (fixed_sequence.py: tput_per_gpu = total tokens/s / GPUs,
             # intvty = 1000 / TPOT ms), or the log's last line
  if [[ -s $O/infx/$1.json ]]; then python3 $D/infx_summary.py $O/infx/$1.json 8 2>&1 | tail -n 1
  else tail -n 1 $O/$1.log | cut -c1-500; fi
}
step() {  # NAME COMMAND...: once
  local n=$1; shift; cur=$n
  [[ -e $O/.done-$n ]] && return 0
  local t0=$(date +%s); "$@" > $O/$n.log 2>&1; local rc=$?
  log "$n rc=$rc $(( $(date +%s) - t0 ))s :: $(summary $n)"
  [[ $rc == 0 ]] && touch $O/.done-$n; return $rc
}
done_all() { local s; for s; do [[ -e $O/.done-$s ]] || return 1; done; }
infx() {  # NAME ISL OSL CONC PROMPTS WARMUPS: fixed_seq.py's client_argv, with --tokenizer the local checkpoint
  rm -f $O/infx/$1.json
  timeout 7200 env PYTHONSAFEPATH=1 PYTHONPATH=$D/infx-client $D/infx-venv/bin/python -m infx.bench_serving.benchmark_serving \
    --model "$model" --backend vllm --base-url $URL --dataset-name random --random-input-len $2 --random-output-len $3 \
    --random-range-ratio 0.8 --num-prompts $5 --max-concurrency $4 --request-rate inf --ignore-eos --save-result \
    --num-warmups $6 --percentile-metrics ttft,tpot,itl,e2el --result-dir $O/infx --result-filename $1.json --tokenizer $M \
    || return 1
  python3 -c 'import json, sys; r = json.load(open(sys.argv[1])); sys.exit(0 if r["completed"] == r["num_prompts"] else 1)' $O/infx/$1.json
}

if ! done_all A-py-replies; then
  py_serve && step A-py-replies $PYTHON host/serve/compare_serve.py --py 8101 --vx 8101 --prompt $D/short.txt \
    --prompt $D/long.txt --out $O/cmp-py
  stop
fi
STEPS=(B-vx-replies B-1k1k-c1 B-8k1k-c1 B-8k1k-c4 B-32k1k-c1 B-gsm8k B-64k1k-c1)
if ! done_all "${STEPS[@]}"; then
  if vx_serve; then
    step B-vx-replies $PYTHON host/serve/compare_serve.py --py 8102 --vx 8102 --prompt $D/short.txt --prompt $D/long.txt \
      --out $O/cmp-vx
    [[ -e $O/.done-A-py-replies ]] && step B-same-as-python $PYTHON $D/cmp_offline.py $O/cmp-py/replies-py.json $O/cmp-vx/replies-vx.json
    curl -s $URL/health > $O/B-health.json
    step B-1k1k-c1 infx B-1k1k-c1 1024 1024 1 10 2
    step B-8k1k-c1 infx B-8k1k-c1 8192 1024 1 10 2
    step B-8k1k-c4 infx B-8k1k-c4 8192 1024 4 40 8
    step B-32k1k-c1 infx B-32k1k-c1 32768 1024 1 4 1
    step B-gsm8k timeout 7200 $PYTHON benchmarks/gsm8k.py --base-url $URL --output $O/B-gsm8k.json
    step B-64k1k-c1 infx B-64k1k-c1 63488 1024 1 2 1
    curl -s $URL/health > $O/B-health-end.json
  fi
  stop
fi
cur=end; sync
log "JOB-DONE $(date -u +%T): $(ls -a $O | grep -c '^\.done-') steps done"
