#!/bin/bash
# Guard for the 8x H200 (ID in $1) in REGION ($3, default eu-west1): every 2 min, its state and that region's H200
# spot price. Adds the running cost (8 GPUs x price x 2 min, while RUNNING or STOPPING: a start that fails for want of GPUs is not billed) to SPENT ($2); stops the instance when
# the price is over $2.50/GPU-h (the $20/h cap) or the spend reaches CAP ($4, default 12). Exits when the instance is gone.
N=~/.nebius/bin/nebius; ID=$1; spent=${2:-0}; REGION=${3:-eu-west1}; CAP=${4:-12}
while true; do
  st=$($N compute instance get --id $ID --format json 2> /dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['status']['state'])" 2> /dev/null || echo GONE)
  pr=$($N billing v1alpha1 spot-price list --all --format json 2> /dev/null | python3 -c "
import json,sys
for it in json.load(sys.stdin)['items']:
    if 'H200' in it['product_title'] and it['region']=='$REGION': print(it['price']['value'])" 2> /dev/null)
  if [[ ( $st == RUNNING || $st == STOPPING ) && -n $pr ]]; then spent=$(python3 -c "print(round($spent + 8 * $pr * 2 / 60, 3))"); fi
  echo "$(date -u +%T) state=$st price=$pr spent=\$$spent"
  [[ $st == GONE ]] && { echo "instance gone, guard exits"; exit 0; }
  over=$(python3 -c "print(1 if ('$pr' and float('$pr') > 2.50) or $spent >= $CAP else 0)")
  if [[ $over == 1 && ( $st == RUNNING || $st == STARTING ) ]]; then
    echo "OVER (price or budget): stopping"; $N compute instance stop --id $ID --async 2>&1 | tail -1
  fi
  sleep 120
done
