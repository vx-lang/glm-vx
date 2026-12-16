#!/usr/bin/env bash
# Compile ordinary per-thread Vx functions to NVIDIA PTX; never execute on the CPU:
#   gpu/toolchain/build_ptx.sh --source FILE.vx --output OUT.ptx [--arch sm_NN] [--shared-floats N] [--vxc VXC]
#     [--keep-ir] [--ptxas PTXAS] [--ptxas-arch sm_NN]
#
# vxc --emit-llvm writes the kernels as LLVM-dialect MLIR; mlir-translate makes it LLVM IR; adapt_ir.awk maps the
# small device ABI (ABI.md) to NVVM intrinsics and makes each glm_vx_gpu_* function a ptx_kernel; opt and llc
# (LLVM 22, with NVPTX) optimize it and emit the PTX, which adapt_ir.awk checks: exactly the entries, fully
# inlined (no device call), with hardware thread indexing. All numerical algorithms stay in the .vx source.
# The PTX and a record of it (OUT.json: the source and PTX hashes, the target, the entries, the hardware features
# and the tool versions) are written only after every step succeeded; with --ptxas also OUT.cubin and
# OUT.ptxas.log, and --keep-ir keeps the MLIR, the LLVM IR, the adapted and the optimized IR beside them.
#
# Needs vxc v0.0.2 or newer and LLVM 22's mlir-translate, opt and llc on PATH (or in VX_GPU_LLVM_BIN), bash, awk
# and sha256sum. VXC may name vxc.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ADAPT=("${AWK:-awk}" -f "$HERE/json.awk" -f "$HERE/adapt_ir.awk")

die() { printf 'error: %s\n' "$*" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
tool() {  # NAME [DIR]: the executable, or fail
  local path
  path=$(command -v "${2:+$2/}$1") || die "required executable $1 unavailable; configure PATH/VX_GPU_LLVM_BIN"
  printf '%s\n' "$path"
}
first_line() { sed -e '/^[[:space:]]*$/d' | sed -n '1{s/^[[:space:]]*//;s/[[:space:]]*$//;p;}'; }
run() {  # OUT COMMAND...: COMMAND's standard output into OUT, or fail with what it said
  local out=$1; shift
  "$@" > "$out" 2> "$work/stderr" || die "command failed ($?): $*
$(cat "$work/stderr")
$(cat "$out")"
}

source= output= arch=sm_80 shared=256 vxc=${VXC:-vxc} keep=0 ptxas= ptxas_arch=
while (($#)); do
  opt=$1 value=
  case $opt in
    --keep-ir) keep=1; shift; continue ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    --*=*) value=${opt#*=}; opt=${opt%%=*}; shift ;;
    --source|--output|--arch|--shared-floats|--vxc|--ptxas|--ptxas-arch)
      (($# >= 2)) || die "$opt needs a value"; value=$2; shift 2 ;;
    *) die "unknown argument $opt" ;;
  esac
  case $opt in
    --source) source=$value ;; --output) output=$value ;; --arch) arch=$value ;; --shared-floats) shared=$value ;;
    --vxc) vxc=$value ;; --ptxas) ptxas=$value ;; --ptxas-arch) ptxas_arch=$value ;;
    *) die "unknown argument $opt" ;;
  esac
done
[[ -n $source && -n $output ]] || die "--source and --output are required"
# The supported targets are explicit, so an unknown one cannot fall back to an LLVM default.
case $arch in
  sm_70|sm_72|sm_75|sm_80|sm_86|sm_87) ptx_isa=76 ;;
  sm_89|sm_90) ptx_isa=78 ;;
  sm_90a) ptx_isa=80 ;;
  *) die "--arch must be one of sm_70 sm_72 sm_75 sm_80 sm_86 sm_87 sm_89 sm_90 sm_90a; got $arch" ;;
esac
# ptxas assembles for the device's own arch, which may be newer than the PTX target (sm_80 PTX assembles for
# sm_90, as the driver JIT does on an H100), never older.
target=${ptxas_arch:-$arch}
[[ $target =~ ^sm_([0-9]+)a?$ ]] || die "ptxas arch must look like sm_90; got '$target'"
((BASH_REMATCH[1] >= ${arch:3:2})) || die "ptxas arch $target is older than the PTX target $arch"
[[ $shared =~ ^[0-9]+$ ]] && ((shared >= 33 && shared <= 12288)) || die 'shared-floats must be in [33,12288] (max 48 KiB)'
[[ -f $source ]] || die "no source $source"

work=$(mktemp -d "${TMPDIR:-/tmp}/vx-ptx-XXXXXX")
trap 'rm -rf "$work"' EXIT
vxc=$(tool "$vxc")
[[ -n $ptxas ]] && ptxas=$(tool "$ptxas")
translate=$(tool mlir-translate "${VX_GPU_LLVM_BIN:-}") opt=$(tool opt "${VX_GPU_LLVM_BIN:-}") llc=$(tool llc "${VX_GPU_LLVM_BIN:-}")
declare -A version
for t in vxc translate opt llc; do
  run "$work/version" "${!t}" --version
  version[$t]=$(first_line < "$work/version")
  if [[ $t != vxc ]] && ! grep -q 'LLVM version 22\.' "$work/version"; then
    die "$(basename "${!t}") must use LLVM 22; got ${version[$t]}"
  fi
done
mkdir -p "$(dirname "$output")"

run "$work/source.mlir" "$vxc" --emit-llvm "$(realpath "$source")"
run "$work/source.ll" "$translate" --mlir-to-llvmir "$work/source.mlir"
if grep -q '@vx_gpu_mma_tf32_m16n8k8' "$work/source.ll" && ((${arch:3:2} < 80)); then
  die "TF32 MMA requires sm_80 or newer"
fi
"${ADAPT[@]}" -v MODE=adapt -v SHARED="$shared" -v ENTRIES_OUT="$work/entries" "$work/source.ll" > "$work/device.ll"
run "$work/opt.out" "$opt" -S '-passes=always-inline,default<O3>,verify' "$work/device.ll" -o "$work/optimized.ll"
run "$work/llc.out" "$llc" -march=nvptx64 "-mcpu=$arch" "-mattr=+ptx$ptx_isa" -O3 "$work/optimized.ll" -o "$work/kernel.ptx"

record=(-v MODE=json -v ENTRIES="$(tr '\n' ' ' < "$work/entries")" -v ARCH="$arch" -v SOURCE_SHA="$(sha "$source")"
        -v PTX_SHA="$(sha "$work/kernel.ptx")" -v SHARED="$shared" -v TOOL_VXC="${version[vxc]}"
        -v TOOL_TRANSLATE="${version[translate]}" -v TOOL_OPT="${version[opt]}" -v TOOL_LLC="${version[llc]}")
"${ADAPT[@]}" "${record[@]}" "$work/kernel.ptx" > /dev/null
if [[ -n $ptxas ]]; then
  run "$work/ptxas.version" "$ptxas" --version
  rc=0
  "$ptxas" "-arch=$target" -v "$work/kernel.ptx" -o "$work/kernel.cubin" > "$work/ptxas.out" 2> "$work/ptxas.err" || rc=$?
  ((rc == 0)) || die "NVIDIA ptxas failed ($rc):
$(cat "$work/ptxas.err")"
  [[ -f $work/kernel.cubin ]] || die 'ptxas succeeded without producing a cubin'
  cat "$work/ptxas.out" "$work/ptxas.err" > "$work/ptxas.log"
  record+=(-v PTXAS_VERSION="$work/ptxas.version" -v PTXAS_ARCH="$target" -v CUBIN_SHA="$(sha "$work/kernel.cubin")")
fi
"${ADAPT[@]}" "${record[@]}" "$work/kernel.ptx" > "$work/record.json"

# Publish only after every compiler and structural check succeeded.
stem=$output
case $(basename "$output") in *.*) stem=${output%.*} ;; esac
if ((keep)); then
  for f in source.mlir source.ll device.ll optimized.ll; do cp "$work/$f" "$stem.$f"; done
fi
if [[ -n $ptxas ]]; then
  cp "$work/kernel.cubin" "$stem.cubin"
  cp "$work/ptxas.log" "$stem.ptxas.log"
fi
cp "$work/kernel.ptx" "$output"
cp "$work/record.json" "$stem.json"
cat "$work/record.json"
