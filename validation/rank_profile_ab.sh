#!/usr/bin/env bash
# validation/rank_profile_ab.sh REPO_A REPO_B OUT [ROUNDS] [-- rank_profile args...]
#
# Two builds of glm-vx (each a checkout with its kernels built: gpu/build.sh, gpu/spawn/build.sh,
# gpu/spawn/fp8_gemm/build.sh) through validation/rank_profile.py on one GPU, alternating A B, B A, A B, ... for
# ROUNDS rounds (default 3), each run in its own process, the GPU idle before each. Then the first round's outputs are
# compared (rank_profile --compare: per-part GPU ms, 78-layer estimates, logits drift) and each round's W1 wall, chunk
# wall and decode medians are listed, so the spread between rounds is visible. A finished run (its summary.txt) is
# skipped on a rerun. The script runs from this checkout against each repo's gpu/ and validation/ modules, so it
# profiles builds that predate it. For two option sets of one build, run rank_profile twice with different --options
# and --compare the two outputs.
#
#   PYTHON=.venv/bin/python validation/rank_profile_ab.sh ../main ../branch run/ab 3 -- --layers 4 --long 2048
set -u
[ $# -ge 3 ] || { sed -n 2,13p "$0"; exit 2; }
A=$(realpath "$1") B=$(realpath "$2") OUT=$(realpath -m "$3"); shift 3
ROUNDS=3
if [ $# -gt 0 ] && [ "$1" != -- ]; then ROUNDS=$1; shift; fi
[ "${1:-}" = -- ] && shift
PY=${PYTHON:-python}
SELF=$(dirname "$(realpath "$0")")
mkdir -p "$OUT"
idle() { until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 5; done; }
for r in $(seq "$ROUNDS"); do
  if [ $((r % 2)) = 0 ]; then order="B A"; else order="A B"; fi
  for v in $order; do
    repo=$A; [ $v = B ] && repo=$B
    run=$OUT/$v-r$r
    [ -s "$run/summary.txt" ] && { echo "$v-r$r: done before"; continue; }
    idle
    (cd "$repo" && PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$PY" "$SELF/rank_profile.py" --output "$run" "$@" \
      > "$run.log" 2>&1); rc=$?
    echo "$v-r$r: rc=$rc $(grep -E '^w1 wall|^decode step|^long start' "$run.log" | tr '\n' ' ')"
  done
done
"$PY" "$SELF/rank_profile.py" --compare "$OUT/A-r1" "$OUT/B-r1" | tee "$OUT/compare.txt"
echo
for v in A B; do
  for r in $(seq "$ROUNDS"); do
    [ -s "$OUT/$v-r$r/rank_profile.json" ] || continue
    "$PY" - "$OUT/$v-r$r/rank_profile.json" "$v-r$r" << 'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
longs = ', '.join(f"chunk at {x['start']} {x['wall_ms']:.1f}" for x in d.get('long', []))
dec = f", decode {d['decode']['step_median_ms']:.3f}" if 'decode' in d else ''
print(f"{sys.argv[2]}: W1 {d['w1']['wall_median_ms']:.1f} ms, {longs}{dec}")
EOF
  done
done | tee -a "$OUT/compare.txt"
