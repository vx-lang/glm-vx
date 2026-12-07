#!/bin/bash
# GLM-5.3 (zai-org/GLM-5.3, block FP8, 756 GB) into ~/glm-h200/GLM-5.3 over plain HTTP (HF xet stalled on a VM
# before). A preemption can leave files written just before it short or wrong (lost writes), so a rerun first hashes
# the files written in the 15 minutes before the newest one, and after each download round every file's size is
# checked against the Hub's; a bad file is deleted and fetched again, at most 3 rounds. DL-OK in dl.log when all match.
set -u
D=$HOME/glm-h200; cd $D; L=$D/dl.log
grep -q DL-OK $L 2> /dev/null && exit 0
[[ -x hfvenv/bin/hf ]] || { python3 -m venv hfvenv && hfvenv/bin/pip install -q -U 'huggingface_hub[cli]'; } > hfvenv.log 2>&1
if [[ -d GLM-5.3 ]]; then
  echo "resume $(date -u +%T): hashing the newest files" >> $L
  hfvenv/bin/python verify_dl.py GLM-5.3 --hash-recent 900 >> $L 2>&1
fi
for round in 1 2 3; do
  t0=$(date +%s); echo "round $round start $(date -u +%T)" >> $L
  HF_HUB_DISABLE_XET=1 hfvenv/bin/hf download zai-org/GLM-5.3 --local-dir GLM-5.3 --max-workers 24 > dl-hf.log 2>&1
  echo "hf rc=$? $(( $(date +%s) - t0 ))s $(du -sb GLM-5.3 | cut -f1) bytes" >> $L
  sync
  if hfvenv/bin/python verify_dl.py GLM-5.3 >> $L 2>&1; then echo "DL-OK $(date -u +%T)" >> $L; exit 0; fi
done
echo "DL-FAILED $(date -u +%T)" >> $L
