#!/bin/bash
# On the H200 (glm-h200-1gpu, after j8b95.sh and jctl.sh: env-8b95.sh and repo-main exist): the rest of #71
# step 2. Unpacks host2.tgz (the gpu-sys-2 worktree's host/) into repo-main (d2cca80; every gpu/ file the checks
# use equals origin/main 1abafbb's), builds scale, fp8_matvec_cvt_tiles and fp8_gemm's kernels, builds the Vx
# check and runs check_gpu_sys.py in all its modes. Results in ~/glm-h200/jgpusys2.log and ~/glm-h200/gpusys2-work/.
set -u
D=$HOME/glm-h200; L=$D/jgpusys2.log; cd $D; . $D/env-8b95.sh
command -v z3 > /dev/null || { echo "NO z3" >> $L; exit 1; }
# Vx's collectives (the peer check) dlopen libnccl.so.2: the pip wheel's when the system has none
# (scripts/pod_restore.sh does the same for env.sh).
if [[ -z ${VX_NCCL_LIB:-} ]] && ! ldconfig -p 2>/dev/null | grep -q 'libnccl\.so\.2 '; then
  nccl=$($PYTHON -c 'import nvidia.nccl, pathlib; print(pathlib.Path(nvidia.nccl.__path__[0]) / "lib" / "libnccl.so.2")' 2>/dev/null || true)
  if [[ -n $nccl && -f $nccl ]]; then export VX_NCCL_LIB=$nccl; fi
fi
cd $D/repo-main && rm -rf host && tar -xzf $D/host2.tgz
echo "start $(date -u +%T) vxc=$($VXC --version) tree=repo-main VX_NCCL_LIB=${VX_NCCL_LIB:-system}" >> $L
KERNELS="scale fp8_matvec_cvt_tiles" bash gpu/spawn/build.sh > $D/gpusys2-spawn.log 2>&1; echo "spawn build rc=$?" >> $L
bash gpu/spawn/fp8_gemm/build.sh > $D/gpusys2-fp8.log 2>&1; echo "fp8_gemm build rc=$?" >> $L
bash host/build.sh > $D/gpusys2-build.log 2>&1; echo "host build rc=$? :: $(tail -n 1 $D/gpusys2-build.log)" >> $L
rm -rf $D/gpusys2-work
$PYTHON host/check_gpu_sys.py --work $D/gpusys2-work > $D/gpusys2-check.log 2>&1
echo "check rc=$? :: $(tail -n 1 $D/gpusys2-check.log)" >> $L
grep -E '^--- [a-z0-9-]+: ' $D/gpusys2-check.log >> $L
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> $L
echo "JOB-DONE $(date -u +%T)" >> $L
