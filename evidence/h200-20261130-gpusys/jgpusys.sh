#!/bin/bash
# On the H200 (glm-h200-1gpu, after j8b95.sh and jctl.sh: env-8b95.sh and repo-main exist): #71 step 2.
# Unpacks host.tgz (the gpu-sys worktree's host/) into repo-main (d2cca80; its gpu/spawn kernels, launchers and
# runtime equal origin/main 4e4dc49's), rebuilds the two kernels' PTX and libraries, builds the Vx check and runs
# check_gpu_sys.py. Results in ~/glm-h200/jgpusys.log and ~/glm-h200/gpusys-work/.
set -u
D=$HOME/glm-h200; L=$D/jgpusys.log; cd $D; . $D/env-8b95.sh
command -v z3 > /dev/null || { echo "NO z3" >> $L; exit 1; }
cd $D/repo-main && rm -rf host && tar -xzf $D/host.tgz
echo "start $(date -u +%T) vxc=$($VXC --version) tree=repo-main" >> $L
KERNELS="scale fp8_matvec_cvt_tiles" bash gpu/spawn/build.sh > $D/gpusys-spawn.log 2>&1; echo "spawn build rc=$?" >> $L
bash host/build.sh > $D/gpusys-build.log 2>&1; echo "host build rc=$? :: $(tail -n 1 $D/gpusys-build.log)" >> $L
rm -rf $D/gpusys-work
$PYTHON host/check_gpu_sys.py --work $D/gpusys-work > $D/gpusys-check.log 2>&1; echo "check rc=$? :: $(tail -n 1 $D/gpusys-check.log)" >> $L
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> $L
echo "JOB-DONE $(date -u +%T)" >> $L
