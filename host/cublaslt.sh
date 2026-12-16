# Sourced by host/build.sh, host/decode/build.sh and host/serve/build.sh (from host/, with CUDA_HOME and CC set):
# sets CUBLASLT_LIB, the libcublasLt the host programs link, and CUBLASLT_DIR, its folder (their rpath).
# CUBLASLT_LIB, if set, is taken as it is (a bare name from CUDA_HOME/lib64 or ldconfig's folders). Otherwise it
# is the first libcublasLt of at least 12.9 in gpu/cublaslt.py's order, so that the Vx host and the Python engine
# run the same library: VX_CUBLASLT_LIB; the pip wheels' nvidia/cu13/lib and nvidia/cublas/lib in the Python
# environment (VIRTUAL_ENV, else the repository's .venv), before the system's, as an image's CUDA may predate
# 12.9; then libcublasLt.so.13, .so.12 and .so in CUDA_HOME/lib64, the folders ldconfig knows, and wherever the
# dynamic linker finds them. host/find_cublaslt.c loads each and asks its version.
if [[ -z ${CUBLASLT_LIB:-} ]]; then
  candidates=()
  [[ -n ${VX_CUBLASLT_LIB:-} ]] && candidates+=("$VX_CUBLASLT_LIB")
  for venv in "${VIRTUAL_ENV:-}" "$PWD/../.venv"; do
    [[ -n $venv ]] || continue
    for nvidia in "$venv"/lib/python3*/site-packages/nvidia; do
      for d in "$nvidia/cu13/lib" "$nvidia/cublas/lib"; do
        for name in libcublasLt.so.13 libcublasLt.so.12; do
          [[ -f $d/$name ]] && candidates+=("$d/$name")
        done
      done
    done
  done
  for name in libcublasLt.so.13 libcublasLt.so.12 libcublasLt.so; do
    for d in "$CUDA_HOME/lib64" $(ldconfig -p 2>/dev/null | sed -n "s|.*$name .*=> \(.*\)/[^/]*$|\1|p"); do
      [[ -f $d/$name ]] && candidates+=("$d/$name")
    done
    candidates+=("$name")  # wherever the dynamic linker finds it
  done
  mkdir -p build
  "$CC" -O1 -o build/find_cublaslt find_cublaslt.c -ldl
  CUBLASLT_LIB=$(build/find_cublaslt "${candidates[@]}") ||
    { echo "no libcublasLt of at least 12.9 among: ${candidates[*]}" >&2; exit 1; }
fi
if [[ $CUBLASLT_LIB != */* ]]; then
  for d in "$CUDA_HOME/lib64" $(ldconfig -p 2>/dev/null | sed -n "s|.*$CUBLASLT_LIB .*=> \(.*\)/[^/]*$|\1|p"); do
    [[ -f $d/$CUBLASLT_LIB ]] && { CUBLASLT_LIB=$d/$CUBLASLT_LIB; break; }
  done
fi
[[ -f $CUBLASLT_LIB ]] || { echo "no libcublasLt found (CUBLASLT_LIB=$CUBLASLT_LIB)" >&2; exit 1; }
CUBLASLT_DIR=$(dirname "$(realpath "$CUBLASLT_LIB")")
