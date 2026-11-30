#!/bin/bash
# A tensor-parallel job of host/build/glm_decode (#71, step 4): N processes, rank r on GPU r, each with the
# same glm_decode options; rank r writes to OUT/r<r> (its OUT_DIR) and OUT/r<r>/log.txt. Every rank sees
# every GPU, as gpu/tp_serve.py runs its ranks (the peer buffer's CUDA IPC needs that). The ranks find
# each other through a new VX_NCCL_ID_FILE (std::collective's join_job). A rank that fails leaves the
# others waiting in a collective, so the first failure stops the job.
#
#   host/decode/ranks.sh N MODEL_DIR BUILD_DIR OUT [glm_decode options: --prompt P --generate G ...]
set -u
if [ $# -lt 4 ]; then
  echo "usage: $0 N MODEL_DIR BUILD_DIR OUT [glm_decode options]" >&2
  exit 2
fi
n=$1 model=$2 build=$3 out=$4
shift 4
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
export VX_NCCL_ID_FILE=$tmp/nccl-id  # absent until rank 0 writes it
pids=()
for r in $(seq 0 $((n - 1))); do
  mkdir -p "$out/r$r"
  "$root/host/build/glm_decode" "$model" "$build" "$out/r$r" --rank "$r" --ranks "$n" "$@" > "$out/r$r/log.txt" 2>&1 &
  pids+=($!)
done
rc=0
left=$n
while [ $left -gt 0 ]; do
  wait -n -p done_pid
  code=$?
  left=$((left - 1))
  if [ $code -ne 0 ]; then
    for r in $(seq 0 $((n - 1))); do
      [ "${pids[$r]}" = "$done_pid" ] && echo "rank $r exited $code: $(tail -n 2 "$out/r$r/log.txt")" >&2
    done
    kill "${pids[@]}" 2> /dev/null
    rc=1
    break
  fi
done
wait 2> /dev/null
rm -rf "$tmp"
for r in $(seq 0 $((n - 1))); do
  echo "rank $r: $(tail -n 1 "$out/r$r/log.txt")"
done
exit $rc
