#!/usr/bin/env bash
# Build the tensor-core probes into gpu/build/spawn/probes/ (not part of gpu/spawn/build.sh). A
# probe named *_sm80.vx builds with machine-sm80.vx, *_sm90a.vx with machine-sm90a.vx. Needs a
# vxc with register tensors (Vx PR #2058, on main; it replaced #1991) and, for sm_90a, the chip from the
# machine file (#1989).
# With PTXAS set, each probe is assembled for its chip and the script prints ptxas -v, whether the
# PTX has a __local_depot, and the size of the cubin's .text section (the SASS; READELF, default readelf).
set -euo pipefail
cd "$(dirname "$0")/../../.."
: "${OUT:=gpu/build/spawn/probes}"
mkdir -p "$OUT"
for source in gpu/spawn/probes/*_sm[0-9]*.vx; do
  name=$(basename "$source" .vx)
  chip=${name##*_}
  bash gpu/spawn/build_kernel.sh --source "$source" --output "$OUT/$name.ptx" \
    --machine "gpu/spawn/probes/machine-$chip.vx"
  if grep -q __local_depot "$OUT/$name.ptx"; then echo "$name: PTX has a __local_depot"; fi
  if [[ -n "${PTXAS:-}" ]]; then
    "$PTXAS" -arch="sm_${chip#sm}" -v "$OUT/$name.ptx" -o "$OUT/$name.cubin" 2>&1 | sed "s/^/$name: /"
    while read -r section _type _address _offset size _rest; do
      if [[ $section == .text.* ]]; then
        echo "$OUT/$name.cubin: $section $((16#$size)) bytes ($((16#$size / 16)) SASS instructions)"
      fi
    done < <("${READELF:-readelf}" -SW "$OUT/$name.cubin" | sed 's/^ *\[ *[0-9]*\] *//')
  fi
done
