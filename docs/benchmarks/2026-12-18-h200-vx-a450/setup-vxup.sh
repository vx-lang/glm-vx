#!/bin/bash
# The 1x H200 box for the Vx upgrade check (jvxup.sh): the Vx 8b955de6e toolchain bundle, z3, the venv, env-8b95.sh;
# two copies of glm-vx (repo-8b95, repo-a450), each with its dev-box kernel build in gpu/build. Resumable.
set -u
D=$HOME/vxup; cd $D
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd python3.12-venv python3-dev z3 > apt.log 2>&1 \
  || { sudo apt-get update -q >> apt.log 2>&1 && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd python3.12-venv python3-dev z3 >> apt.log 2>&1; } \
  || { tail -n 3 apt.log; exit 1; }
[[ -f repo/README.md ]] || { rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo; } || exit 1
for x in 8b95 a450; do
  if [[ ! -f repo-$x/gpu/build/kernels.ptx ]]; then
    rm -rf repo-$x && cp -a repo repo-$x && mkdir -p repo-$x/gpu/build && tar -xzf build-$x.tar.gz -C repo-$x/gpu/build || exit 1
  fi
done
if [[ ! -f vxtc-8b95/env.sh ]]; then
  sudo bash repo/scripts/pod_restore.sh vx-toolchain-8b955de6e.tar.zst $D/vxtc-8b95 > restore.log 2>&1 || { tail -n 3 restore.log; exit 1; }
  sudo chown -R "$USER": vxtc-8b95
fi
if ! venv/bin/python -c 'import glm_vx, numpy' 2> /dev/null; then
  rm -rf venv && python3 -m venv venv && venv/bin/pip install -q -e "repo[test]" > pip.log 2>&1 || { tail -n 3 pip.log; exit 1; }
fi
envfile() {  # NAME TOOLCHAIN_DIR
  cat > env-$1.sh <<X
. $2/env.sh
export PATH=$D/venv/bin:/usr/local/cuda/bin:\$PATH
export PYTHON=$D/venv/bin/python OMP_NUM_THREADS=8
export VX_RUNTIME_DIR=$2/lib VX_SHIMS_DIR=$2/lib VX_DISPATCH_LIB=$2/lib/libvx_cuda_dispatch.so
X
}
envfile 8b95 $D/vxtc-8b95
. ./env-8b95.sh
echo "vxc: $($VXC --version)  z3: $(z3 --version)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
echo setup-ok
