#!/bin/bash
# On the GPU box, beside jengine.sh: Vx PR #4426 (vx-94's fix for Vx #4424: a spawn on a declared GPU runs on the GPU
# current on the calling thread). Builds the a5a4e4a32 toolchain bundle here (glibc 2.39), then host/build.sh's
# gpu_sys_check with it (repo-4426) and with 8b95 (repo-ctl, the control), and runs host/check_gpu_sys.py's direct
# mode on device 1's primary context (Vx's runtime launches on the gpu_sys stream there), plus every mode on device 0
# with the fix. One line of ~/glm-h200/j4426.log a result.
set -u
D=$HOME/glm-h200; L=$D/j4426.log; W=$D/w4426; cd $D; mkdir -p $W
echo "start $(date -u +%T)" >> $L
sudo dpkg --configure -a > /dev/null 2>&1   # an apt run that a preemption cut
t0=$(date +%s)
[[ -f $D/vx-toolchain-a5a4e4a32.tar.zst ]] || sudo bash repo/scripts/pod_build_bundle.sh $D/vx-src-a5a4e4a32.tar.gz $D/vx-toolchain-8b955de6e.tar.zst /root/vx-bundle \
  > $W/bundle.log 2>&1
echo "bundle rc=$? $(( $(date +%s) - t0 ))s :: $(grep -E 'glibc needed|^ok:' $W/bundle.log | tr '\n' ' ')" >> $L
[[ -f $D/vx-toolchain-a5a4e4a32.tar.zst ]] || { sudo cp /root/vx-bundle/vx-toolchain-a5a4e4a32.tar.zst $D/ && sudo chown $USER: $D/vx-toolchain-a5a4e4a32.tar.zst; }
[[ -f $D/vxtc-4426/env.sh ]] || sudo bash repo/scripts/pod_restore.sh $D/vx-toolchain-a5a4e4a32.tar.zst $D/vxtc-4426 > $W/restore.log 2>&1
echo "restore rc=$? :: $(tail -n 1 $W/restore.log)" >> $L
sudo chown -R "$USER": $D/vxtc-4426
for t in repo-4426 repo-ctl; do [[ -x $D/$t/host/build/gpu_sys_check ]] && continue; rm -rf $D/$t; mkdir $D/$t; tar -xzf repo-vx-engine.tar.gz -C $D/$t --strip-components=1; done
PY=$D/repo/.venv/bin/python
[[ -x $D/repo-ctl/host/build/gpu_sys_check ]] || ( . $D/env-8b95.sh; cd $D/repo-ctl && PYTHON=$PY bash host/build.sh > $W/build-ctl.log 2>&1; echo "ctl host/build.sh rc=$?" >> $L )
[[ -x $D/repo-4426/host/build/gpu_sys_check ]] || ( . $D/vxtc-4426/env.sh; export PATH=/usr/local/cuda/bin:$PATH; cd $D/repo-4426 && PYTHON=$PY bash host/build.sh > $W/build-fix.log 2>&1
  echo "fix host/build.sh rc=$? vxc=$($VXC --version 2>&1 | head -1)" >> $L )
# The binaries load their own toolchain's libraries by RUNPATH; LD_LIBRARY_PATH (env-8b95.sh sets it) would win.
for t in ctl fix; do
  r=$D/repo-4426; [[ $t == ctl ]] && r=$D/repo-ctl
  printf '#!/bin/bash\nLD_LIBRARY_PATH= exec %s "$@"\n' $r/host/build/gpu_sys_check > $W/run-$t.sh; chmod +x $W/run-$t.sh
done
# check_gpu_sys.py's references come from repo's gpu/build/spawn (jengine.sh builds it with 8b95).
for _ in $(seq 360); do grep -q 'gpu/spawn/fp8_gemm/build.sh rc=' $D/jengine.log 2>/dev/null && break; sleep 10; done
. $D/env-8b95.sh; cd $D/repo
if [[ -z ${VX_NCCL_LIB:-} ]] && ! ldconfig -p 2>/dev/null | grep -q 'libnccl\.so\.2 '; then
  nccl=$($PY -c 'import nvidia.nccl, pathlib; print(pathlib.Path(nvidia.nccl.__path__[0]) / "lib" / "libnccl.so.2")' 2>/dev/null || true)
  [[ -n $nccl && -f $nccl ]] && export VX_NCCL_LIB=$nccl
fi
ldd $D/repo-4426/host/build/gpu_sys_check | grep -E 'vx_cuda_dispatch|vx_std_core' > $W/ldd-fix.txt
env LD_LIBRARY_PATH= ldd $D/repo-4426/host/build/gpu_sys_check | grep -E 'vx_cuda_dispatch|vx_std_core' >> $W/ldd-fix.txt
run() {  # NAME BINARY ARGS...
  local n=$1 b=$2; shift 2
  $PY host/check_gpu_sys.py --binary $b --work $W/$n "$@" > $W/$n.log 2>&1
  echo "$n rc=$? :: $(grep -E '^--- [a-z0-9-]+: ' $W/$n.log | tr '\n' ' ') $(tail -n 1 $W/$n.log | cut -c1-300)" >> $L
}
$PY host/check_gpu_sys.py --static-only --binary $D/repo-4426/host/build/gpu_sys_check --work $W/static-fix > $W/static-fix.log 2>&1
echo "static-fix rc=$? :: $(tr '\n' ' ' < $W/static-fix.log | cut -c1-400)" >> $L
run ctl-d1 $W/run-ctl.sh --modes direct --device 1
run ctl-d0 $W/run-ctl.sh --modes direct
run fix-d1 $W/run-fix.sh --modes direct --device 1
run fix-d7 $W/run-fix.sh --modes direct --device 7
run fix-d0-all $W/run-fix.sh
echo "J4426-DONE $(date -u +%T)" >> $L
