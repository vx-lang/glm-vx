#!/bin/bash
# Run each libFuzzer target that front/fuzz/build.sh built for SECONDS seconds (60 by default), from its
# seeds in front/fuzz/corpus/NAME, as securl's tools/run-fuzzers.sh does. The inputs libFuzzer finds go
# to a copy of the seeds in front/build/fuzz/corpus; an input that makes a target crash, leak, hang or
# run out of memory stays in front/build/fuzz as crash-*, leak-*, timeout-* or oom-*. Exits 1 when one did.
#
#   front/fuzz/run.sh [SECONDS] [NAME ...]
set -u
cd "$(dirname "$0")/.." || exit 1
seconds=${1:-60}
if [[ $# -gt 0 ]]; then
  shift
fi
if [[ $# -eq 0 ]]; then
  set -- $(cd fuzz && ls ./*.vx | sed 's|^\./||; s/\.vx$//')
fi
seeds=$PWD/fuzz/corpus
cd build/fuzz || exit 1
fail=0
for name in "$@"; do
  mkdir -p "corpus/$name"
  cp "$seeds/$name/"* "corpus/$name/"
  if ./"fuzz-$name" -max_total_time="$seconds" -timeout=10 -print_final_stats=1 "corpus/$name" \
      > "run-$name.log" 2>&1; then
    runs=$(grep '^stat::number_of_executed_units' "run-$name.log" | sed 's/.*: *//')
    echo "ok   fuzz-$name: $runs inputs in $seconds seconds"
  else
    echo "FAIL fuzz-$name: see front/build/fuzz/run-$name.log"
    grep -E 'ERROR|panic|deadly|leak of|Test unit written' "run-$name.log" | head -5
    fail=1
  fi
done
exit $fail
