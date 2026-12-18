#!/bin/bash
# Build the libFuzzer targets of front/fuzz into front/build/fuzz/fuzz-NAME, as securl's
# tools/build-fuzzers.sh does. vxc has no fuzzer option, so each target goes through LLVM: vxc writes
# the LLVM dialect of MLIR (--action emit-llvm), mlir-translate turns it into LLVM IR, and clang adds
# libFuzzer's coverage (-fsanitize=fuzzer-no-link) and AddressSanitizer, whose LeakSanitizer stops on a
# value that is never freed. The shim gives each input to the target's `vx_fuzz_one`, and carries
# small-tokenizer.json for the tokenizer targets. `front` is compiled with --no-trusted-code, as in
# front/build.sh; the targets and fuzz/lib are the trusted side.
#
#   front/fuzz/build.sh [NAME ...]
#
# VXC, VX_RUNTIME_DIR and VX_SHIMS_DIR as for front/build.sh; CLANG (clang) must have libFuzzer.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${VXC:=vxc}"
if [[ -n ${VX_TOOLCHAIN:-} ]]; then : "${VX_RUNTIME_DIR:=$VX_TOOLCHAIN/lib}" "${VX_SHIMS_DIR:=$VX_TOOLCHAIN/lib}"; fi
: "${VX_RUNTIME_DIR:=$(dirname "$(command -v "$VXC")")}"
: "${VX_SHIMS_DIR:=$(dirname "$(find "$VX_RUNTIME_DIR/build" -name libvx_mlir_shims.so -newer "$VXC" 2>/dev/null | head -1 || true)")}"
: "${CLANG:=clang}"
LLVM_LIB=$(llvm-config --libdir)
out=build/fuzz
mkdir -p "$out"
cat > "$out/shim.c" <<SHIM
#include <stddef.h>
#include <stdint.h>
int vx_fuzz_one(const uint8_t *data, long len);
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  vx_fuzz_one(data, (long)size);
  return 0;
}
extern const uint8_t fuzz_fixture_start[], fuzz_fixture_end[];
long fuzz_fixture_size(void) { return fuzz_fixture_end - fuzz_fixture_start; }
const uint8_t *fuzz_fixture_data(void) { return fuzz_fixture_start; }
__asm__(".section .rodata\n.global fuzz_fixture_start\nfuzz_fixture_start:\n"
        ".incbin \"$PWD/fuzz/small-tokenizer.json\"\n.global fuzz_fixture_end\nfuzz_fixture_end:\n.previous\n");
SHIM
if [[ $# -eq 0 ]]; then
  set -- $(cd fuzz && ls ./*.vx | sed 's|^\./||; s/\.vx$//')
fi
for name in "$@"; do
  "$VXC" "fuzz/$name.vx" --package front="$PWD/src" --package fuzz="$PWD/fuzz/lib" --no-trusted-code front \
    --action emit-llvm > "$out/$name.mlir"
  mlir-translate --mlir-to-llvmir "$out/$name.mlir" -o "$out/$name.ll"
  "$CLANG" -O1 -g -Wno-override-module -fsanitize=fuzzer-no-link,address -c "$out/$name.ll" -o "$out/$name.o"
  "$CLANG" -g -fsanitize=fuzzer,address "$out/shim.c" "$out/$name.o" -o "$out/fuzz-$name" \
    -Wl,-rpath,"$LLVM_LIB" -Wl,-rpath,"$VX_RUNTIME_DIR" -Wl,-rpath,"$VX_SHIMS_DIR" \
    "$LLVM_LIB/libmlir_c_runner_utils.so" "$LLVM_LIB/libmlir_runner_utils.so" "$VX_RUNTIME_DIR/libvx_std_core.so" \
    "$VX_SHIMS_DIR/libvx_mlir_shims.so" -Wl,--allow-shlib-undefined -lm
  echo "built front/build/fuzz/fuzz-$name"
done
