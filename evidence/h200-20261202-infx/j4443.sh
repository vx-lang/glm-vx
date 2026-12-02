#!/bin/bash
# Vx #4443 (merged as c35ad8ef9, Vx main): the first use of a declared GPU chooses its GPU for the process. As j4426.sh
# did for #4426 (evidence/h200-20261201-engine): builds the c35ad8ef9 toolchain bundle here (glibc 2.39), then
# host/build.sh's gpu_sys_check with it (repo-4443) and with 8b955de6e (repo-ctl, the control), and runs
# host/check_gpu_sys.py's direct mode on devices 1 and 7 (a declared GPU's spawn on a GPU other than 0), and every
# mode on device 0 with c35ad8ef9. Runs while GLM-5.3 downloads; jinfx.sh starts no server before J4443-DONE.
# Resumable. One line of ~/glm-h200/j4443.log a result.
set -u
D=$HOME/glm-h200; L=$D/j4443.log; W=$D/w4443; C=c35ad8ef9; cd $D; mkdir -p $W
echo "start $(date -u +%T)" >> $L
sudo dpkg --configure -a > /dev/null 2>&1
t0=$(date +%s)
if [[ ! -f $D/vx-toolchain-$C.tar.zst ]]; then
  sudo bash repo/scripts/pod_build_bundle.sh $D/vx-src-$C.tar.gz $D/vx-toolchain-8b955de6e.tar.zst /root/vx-bundle > $W/bundle.log 2>&1
  echo "bundle rc=$? $(( $(date +%s) - t0 ))s :: $(grep -E 'glibc needed|^ok:' $W/bundle.log | tr '\n' ' ')" >> $L
  sudo cp /root/vx-bundle/vx-toolchain-$C.tar.zst $D/ && sudo chown $USER: $D/vx-toolchain-$C.tar.zst
fi
if [[ ! -f $D/vxtc-$C/env.sh ]]; then
  sudo bash repo/scripts/pod_restore.sh $D/vx-toolchain-$C.tar.zst $D/vxtc-$C > $W/restore.log 2>&1
  echo "restore rc=$? :: $(tail -n 1 $W/restore.log)" >> $L
  sudo chown -R "$USER": $D/vxtc-$C
fi
for t in repo-4443 repo-ctl; do
  [[ -x $D/$t/host/build/gpu_sys_check ]] && continue
  rm -rf $D/$t; mkdir $D/$t; tar -xzf repo-main.tar.gz -C $D/$t --strip-components=1
done
PY=$D/repo/.venv/bin/python
[[ -x $D/repo-ctl/host/build/gpu_sys_check ]] || ( . $D/env-8b95.sh; cd $D/repo-ctl && PYTHON=$PY bash host/build.sh > $W/build-ctl.log 2>&1
  echo "ctl host/build.sh rc=$? vxc=$($VXC --version 2>&1 | head -1)" >> $L )
[[ -x $D/repo-4443/host/build/gpu_sys_check ]] || ( . $D/vxtc-$C/env.sh; export PATH=/usr/local/cuda/bin:$PATH; cd $D/repo-4443 && PYTHON=$PY bash host/build.sh > $W/build-fix.log 2>&1
  echo "fix host/build.sh rc=$? vxc=$($VXC --version 2>&1 | head -1)" >> $L )
# The binaries load their own toolchain's libraries by RUNPATH; LD_LIBRARY_PATH (env-8b95.sh sets it) would win.
for t in ctl fix; do
  r=$D/repo-4443; [[ $t == ctl ]] && r=$D/repo-ctl
  printf '#!/bin/bash\nLD_LIBRARY_PATH= exec %s "$@"\n' $r/host/build/gpu_sys_check > $W/run-$t.sh; chmod +x $W/run-$t.sh
done
# check_gpu_sys.py's references come from repo's gpu/build/spawn (builds.sh builds it with 8b95).
for _ in $(seq 540); do grep -q 'gpu/spawn/fp8_gemm/build.sh rc=' $D/builds.log 2> /dev/null && break; sleep 10; done
. $D/env-8b95.sh; cd $D/repo
if [[ -z ${VX_NCCL_LIB:-} ]] && ! ldconfig -p 2> /dev/null | grep -q 'libnccl\.so\.2 '; then
  nccl=$($PY -c 'import nvidia.nccl, pathlib; print(pathlib.Path(nvidia.nccl.__path__[0]) / "lib" / "libnccl.so.2")' 2> /dev/null || true)
  [[ -n $nccl && -f $nccl ]] && export VX_NCCL_LIB=$nccl
fi
env LD_LIBRARY_PATH= ldd $D/repo-4443/host/build/gpu_sys_check | grep -E 'vx_cuda_dispatch|vx_std_core' > $W/ldd-fix.txt
run() {  # NAME BINARY ARGS...
  local n=$1 b=$2; shift 2
  grep -q "^$n rc=" $L && return   # done before a preemption
  $PY host/check_gpu_sys.py --binary $b --work $W/$n "$@" > $W/$n.log 2>&1
  echo "$n rc=$? :: $(grep -E '^--- [a-z0-9-]+: ' $W/$n.log | tr '\n' ' ') $(tail -n 1 $W/$n.log | cut -c1-300)" >> $L
}
grep -q '^static-fix rc=' $L || { $PY host/check_gpu_sys.py --static-only --binary $D/repo-4443/host/build/gpu_sys_check --work $W/static-fix > $W/static-fix.log 2>&1
  echo "static-fix rc=$? :: $(tr '\n' ' ' < $W/static-fix.log | cut -c1-400)" >> $L; }
run ctl-d1 $W/run-ctl.sh --modes direct --device 1
run fix-d1 $W/run-fix.sh --modes direct --device 1
run fix-d7 $W/run-fix.sh --modes direct --device 7
run fix-d0-all $W/run-fix.sh
echo "J4443-DONE $(date -u +%T)" >> $L
