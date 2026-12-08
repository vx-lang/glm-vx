#!/usr/bin/env bash
# Build the indexer kernels whose warp's work is inline PTX in an mlir! block (#32) into
# gpu/build/spawn/index_mma/: index_scores_mma_at (bf16, ResidentGLM(index_kernel='mma'), sm_80 PTX),
# and index_key_fp8_at and index_scores_fp8_at (FP8 E4M3, index_kernel='fp8': machine-sm90a.vx, PTX
# 8.4 for the e4m3 mma.sync), and topk_select_warp_at (long_topk='warp', sm_80 PTX); topk_select_ilp_at
# and, with the scores kernels' _hist_at twins (gen_index_mma.py) and topk_select_ilp_hist_at
# (gen_topk_hist.py), long_topk='ilp' and 'ilp_hist'; past topk_blocks_from, the multi-block
# topk_mb_list_at + topk_mb_write_at (topk_common.vx, from gen_topk_hist.py); and index_q_bf16_at and
# index_scores_chunk_at (+ _hist_at), a prefill chunk's scores in one launch (gen_index_chunk.py). PTX only: no host library (lib<kernel>.so), and the CPU emulator cannot
# run them; their tests are the GPU's. gpu/spawn/build.sh runs this script.
set -euo pipefail
cd "$(dirname "$0")/../../.."
: "${PYTHON:=python3}"
: "${OUT:=gpu/build/spawn/index_mma}"
mkdir -p "$OUT"
"$PYTHON" gpu/spawn/index_mma/gen_index_mma.py --check
"$PYTHON" gpu/spawn/index_mma/gen_topk_hist.py --check
"$PYTHON" gpu/spawn/index_mma/gen_index_chunk.py --check
ptxas=()
if [[ -n "${PTXAS:-}" ]]; then ptxas=(--ptxas "$PTXAS"); fi
machine=()
if [[ -n "${MACHINE:-}" ]]; then machine=(--machine "$MACHINE"); fi
for name in index_scores_mma_at index_scores_mma_hist_at index_scores_mma_hist_rows_at index_scores_mma_hist_slots_at index_key_bf16_at index_scores_mma16_at \
            index_scores_mma16_hist_at topk_select_ilp_hist_at topk_mb_list_at topk_mb_write_at \
            index_q_bf16_at; do
  "$PYTHON" gpu/spawn/build.py --source "gpu/spawn/index_mma/$name.vx" --output "$OUT/$name.ptx" \
    "${machine[@]}" "${ptxas[@]}" ${PTXAS:+${PTXAS_ARCH:+--ptxas-arch "$PTXAS_ARCH"}}
done
# A REG tensor holds each lane's A fragments from one query to the next (machine-reg.vx).
for name in index_scores_chunk_at index_scores_chunk_hist_at; do
  "$PYTHON" gpu/spawn/build.py --source "gpu/spawn/index_mma/$name.vx" --output "$OUT/$name.ptx" \
    --machine gpu/spawn/index_mma/machine-reg.vx "${ptxas[@]}" ${PTXAS:+${PTXAS_ARCH:+--ptxas-arch "$PTXAS_ARCH"}}
done
"$PYTHON" gpu/spawn/build.py --source gpu/spawn/index_mma/topk_select_warp_at.vx --output "$OUT/topk_select_warp_at.ptx" \
  "${machine[@]}" "${ptxas[@]}" ${PTXAS:+${PTXAS_ARCH:+--ptxas-arch "$PTXAS_ARCH"}}
"$PYTHON" gpu/spawn/build.py --source gpu/spawn/index_mma/topk_select_ilp_at.vx --output "$OUT/topk_select_ilp_at.ptx" \
  "${machine[@]}" "${ptxas[@]}" ${PTXAS:+${PTXAS_ARCH:+--ptxas-arch "$PTXAS_ARCH"}}
for name in index_key_fp8_at index_scores_fp8_at index_scores_fp8_hist_at; do
  "$PYTHON" gpu/spawn/build.py --source "gpu/spawn/index_mma/$name.vx" --output "$OUT/$name.ptx" \
    --machine gpu/spawn/index_mma/machine-sm90a.vx --ptx-version 8.4 "${ptxas[@]}" ${PTXAS:+--ptxas-arch sm_90a}
done
