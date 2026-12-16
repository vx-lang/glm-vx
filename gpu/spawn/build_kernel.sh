#!/usr/bin/env bash
# Build a glm-vx kernel through Vx's own GPU path (spawn on), with no extern adapter:
#   gpu/spawn/build_kernel.sh --source FILE.vx --output OUT.ptx [--machine M.vx] [--arch sm_NN] [--ptxas PTXAS]
#     [--ptxas-arch sm_NN] [--variant SUFFIX] [--ptx-version X.Y] [--library LIB.so] [--dispatch-lib SO] [--vxc VXC]
#     [--cc CC]
#
# `vxc --emit-ptx` writes the PTX of the one `spawn on(Topology::Device)` region in the source, with the entry named
# after the function that holds it, and a manifest of its parameters: the function's, in declared order (Vx
# docs/lang/abi.md section 3.5). A scalar is passed by value; a tensor of rank r is a memref descriptor of 3 + 2r
# u64 (base pointer, aligned pointer, offset, sizes, strides).
#
# This script checks vxc's manifest against the PTX it wrote (gpu/spawn/spawn.awk): the parameter widths and
# descriptor layout, that exactly the mutable tensors are stored to, and that each tensor is loaded at its element
# width. It writes the PTX and our manifest (OUT.json, which the Vx host and gpu/spawn/launch.py launch from)
# beside it. Nothing is written unless every step succeeds.
#
# The source's comments: `// spawn-include: FILE` pastes FILE (relative to the source's folder) in front;
# `// spawn-vxc: -fFEATURE` passes a vxc feature flag; `// spawn-maxnreg: N` puts `.maxnreg N` on the entry, a
# register budget for ptxas (glm-vx #38: the FP8 conversion kernels keep every load of a tile in flight at 88-104
# registers; Vx has no way to say it yet); `// spawn-variant: SUFFIX INCLUDE [MACHINE]` is one build (--variant
# SUFFIX) with INCLUDE pasted after the includes, the entry renamed <entry>SUFFIX (`-`: no suffix) and MACHINE
# (relative to the source) in place of --machine (glm-vx #38: an sm_90 build with Hopper's e4m3x2 -> f16x2
# conversion, and a `_ref` one with an exact integer decode that must give the same bits).
#
# --arch is the PTX target (default the machine file's `chip:`, else sm_80); --ptxas assembles the PTX for
# --ptxas-arch (default the target: the real device, which may be newer, never older) and fails the build if it
# does not assemble. --ptx-version raises the PTX's .version (vxc pins sm_90a to 8.0; fence.proxy.tensormap needs
# 8.3). --library also compiles the source to a host object (vxc --action emit-obj; needs llvm-config on PATH) and
# links it with Vx's dispatch library (--dispatch-lib, default VX_DISPATCH_LIB) into a shared library whose
# `pub extern fn` Vx's own runtime launches (gpu/spawn/vx_launch.py); the library must carry the checked kernel.
# Needs bash, awk (gawk, mawk or busybox), sha256sum and mktemp.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SPAWN=("${AWK:-awk}" -f "$HERE/../toolchain/json.awk" -f "$HERE/spawn.awk")

die() { printf 'error: %s\n' "$*" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

source= output= machine=$HERE/machine.vx vxc=${VXC:-vxc} ptxas= arch= ptxas_arch= library=
dispatch=${VX_DISPATCH_LIB:-} cc=${CC:-cc} variant= ptx_version=
while (($#)); do
  opt=$1 value=
  case $opt in
    --*=*) value=${opt#*=}; opt=${opt%%=*}; shift ;;
    --source|--output|--machine|--vxc|--ptxas|--arch|--ptxas-arch|--library|--dispatch-lib|--cc|--variant|--ptx-version)
      (($# >= 2)) || die "$opt needs a value"; value=$2; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument $opt" ;;
  esac
  case $opt in
    --source) source=$value ;; --output) output=$value ;; --machine) machine=$value ;; --vxc) vxc=$value ;;
    --ptxas) ptxas=$value ;; --arch) arch=$value ;; --ptxas-arch) ptxas_arch=$value ;; --library) library=$value ;;
    --dispatch-lib) dispatch=$value ;; --cc) cc=$value ;; --variant) variant=$value ;; --ptx-version) ptx_version=$value ;;
    *) die "unknown argument $opt" ;;
  esac
done
[[ -n $source && -n $output ]] || die "--source and --output are required"
[[ -n $ptx_version && -n $library ]] && die "--ptx-version and --library: the library would carry the PTX vxc wrote"
[[ -f $source ]] || die "no source $source"

# vxc takes the chip from the machine file; --arch (as VX_GPU_CHIP) overrides it.
unset VX_GPU_CHIP
[[ -n $arch ]] && export VX_GPU_CHIP=$arch

work=$(mktemp -d "${TMPDIR:-/tmp}/vx-spawn-src-XXXXXX")
trap 'rm -rf "$work"' EXIT
srcdir=$(dirname "$source")
directives=$("${SPAWN[@]}" -v MODE=directives -v VARIANT="$variant" "$source")
field() { printf '%s\n' "$directives" | sed -n "s/^$1 //p"; }

kernel=$source
extra=()
if [[ -n $variant ]]; then
  extra=("$srcdir/$(field vinclude)")
  vmachine=$(field vmachine)
  [[ -n $vmachine ]] && machine=$srcdir/$vmachine
  if [[ $variant != - ]]; then
    "${SPAWN[@]}" -v MODE=rename -v SUFFIX="$variant" "$source" > "$work/renamed.vx"
    kernel=$work/renamed.vx
  fi
fi
[[ -f $machine ]] || die "no machine file $machine"
[[ -n $arch ]] || arch=$("${SPAWN[@]}" -v MODE=chip "$machine")
[[ -n $arch ]] || arch=sm_80
target=$("${SPAWN[@]}" -v MODE=target -v PTX_ARCH="$arch" -v REQ="$ptxas_arch" -v VARIANT="$variant")

# The spawn-includes (shared device helpers), the variant's include, then the kernel.
includes=()
while IFS= read -r f; do [[ -n $f ]] && includes+=("$srcdir/$f"); done < <(field include)
combined=$work/$(basename "$source")
cat "${includes[@]}" "${extra[@]}" "$kernel" > "$combined"
flags=$(field flag | tr '\n' ' ')
flags=${flags% }

machine_abs=$(realpath "$machine")
# shellcheck disable=SC2086  # each flag is one -fFEATURE word
"$vxc" --machine "$machine_abs" $flags --emit-ptx "$combined" -o "$work/kernels.ptx" > /dev/null 2> "$work/vxc.err" ||
  { rc=$?; die "vxc failed ($rc):
$(cat "$work/vxc.err")"; }
[[ -f $work/kernels.ptx && -f $work/kernels.json ]] || die "vxc wrote no PTX or no manifest"
checked=$("${SPAWN[@]}" -v MODE=check -v ARCH="$arch" "$work/kernels.json" "$work/kernels.ptx")
entry=$(printf '%s\n' "$checked" | sed -n 's/^entry //p')
nparams=$(printf '%s\n' "$checked" | sed -n 's/^params //p')
names=$(printf '%s\n' "$checked" | sed -n 's/^names //p')

vxc_ptx_sha=$(sha "$work/kernels.ptx")
ptx=$work/kernels.ptx
raised_from=
if [[ -n $ptx_version ]]; then
  raised_from=$("${SPAWN[@]}" -v MODE=version -v VERSION="$ptx_version" "$ptx")
  "${SPAWN[@]}" -v MODE=raise -v VERSION="$ptx_version" "$ptx" > "$work/raised.ptx"
  ptx=$work/raised.ptx
fi
budgets=$(field maxnreg)
maxnreg=
if [[ -n $budgets ]]; then
  [[ $(printf '%s\n' "$budgets" | wc -l) -eq 1 ]] || die 'more than one `// spawn-maxnreg:` line'
  maxnreg=$budgets
  "${SPAWN[@]}" -v MODE=maxnreg -v ENTRY="$entry" -v N="$maxnreg" "$ptx" > "$work/maxnreg.ptx"
  ptx=$work/maxnreg.ptx
fi
mkdir -p "$(dirname "$output")"

assembled=
if [[ -n $ptxas ]]; then
  mkdir "$work/ptxas"
  cp "$ptx" "$work/ptxas/k.ptx"
  if ! "$ptxas" -arch="$target" -v "$work/ptxas/k.ptx" -o "$work/ptxas/k.cubin" > /dev/null 2> "$work/ptxas.log"; then
    die "ptxas failed:
$(cat "$work/ptxas.log")"
  fi
  assembled=$target
fi

lib_name= lib_sha= dispatch_abs=
if [[ -n $library ]]; then
  # The library carries vxc's own image, with no spawn-maxnreg budget: the same kernel as vxc's PTX, which the
  # launch tests run through Vx's own path. Its `pub extern fn` takes every parameter of the function, so they
  # must be exactly the kernel's, in the manifest's order (the arrival count is Vx's host side's, Vx #2188).
  "${SPAWN[@]}" -v MODE=extern -v ENTRY="$entry" -v NAMES="$names" "$combined"
  [[ -n $dispatch && -f $dispatch ]] ||
    die '--library needs --dispatch-lib (or VX_DISPATCH_LIB): the libvx_cuda_dispatch.so vxc was built with'
  dispatch_abs=$(realpath "$dispatch")
  libflags=$("${SPAWN[@]}" -v MODE=directives "$combined" | sed -n 's/^flag //p' | tr '\n' ' ')
  mkdir "$work/lib"
  cp "$combined" "$work/lib/"
  # shellcheck disable=SC2086
  rc=0
  "$vxc" --machine "$machine_abs" $libflags "$work/lib/$(basename "$combined")" --action emit-obj -o "$work/lib/k.o" \
    > /dev/null 2> "$work/lib/vxc.err" || rc=$?
  ((rc == 0)) && [[ -f $work/lib/k.o ]] || die "vxc emit-obj failed ($rc):
$(cat "$work/lib/vxc.err")"
  mkdir -p "$(dirname "$library")"
  if ! "$cc" -shared "$work/lib/k.o" "$dispatch_abs" "-Wl,-rpath,$(dirname "$dispatch_abs")" -o "$library" \
      > /dev/null 2> "$work/lib/cc.err"; then
    die "linking $(basename "$library") failed:
$(cat "$work/lib/cc.err")"
  fi
  # The library carries its kernel in the dispatch payload (`image=`); it must be the PTX that was checked, or a
  # test of Vx's launch would test other code.
  LC_ALL=C tr '\000' '\002' < "$library" |
    LC_ALL=C "${AWK:-awk}" -v out="$work/lib/image" 'BEGIN { RS = "\002" }
      (i = index($0, "image=")) { n++; printf "%s", substr($0, i + 6) > out }
      END { exit n != 1 }' &&
    "${SPAWN[@]}" -v MODE=same "$work/lib/image" "$work/kernels.ptx" &&
    [[ "$(tail -c1 "$work/lib/image" | od -An -c)" == "$(tail -c1 "$work/kernels.ptx" | od -An -c)" ]] ||
    { rm -f "$library"; die "$(basename "$library") does not carry the kernel that --emit-ptx wrote"; }
  lib_name=$(basename "$library") lib_sha=$(sha "$library")
fi

"${SPAWN[@]}" -v MODE=json -v ARCH="$arch" -v FLAGS="$flags" -v MAXNREG="$maxnreg" -v SOURCE_SHA="$(sha "$combined")" \
  -v PTX_SHA="$(sha "$ptx")" -v VXC_VERSION="$("$vxc" --version)" \
  -v RAISED_FROM="$raised_from" -v RAISED_TO="$ptx_version" -v VXC_PTX_SHA="$vxc_ptx_sha" \
  -v PTXAS_ARCH="$assembled" -v PTXAS_LOG="$work/ptxas.log" \
  -v LIBRARY="$lib_name" -v LIBRARY_SHA="$lib_sha" -v DISPATCH="$dispatch_abs" \
  "$work/kernels.json" "$work/kernels.ptx" > "$work/manifest.json"
json=$output
case $(basename "$output") in *.*) json=${output%.*} ;; esac
cp "$ptx" "$output"
cp "$work/manifest.json" "$json.json"
echo "$output: $entry ($nparams params)"
