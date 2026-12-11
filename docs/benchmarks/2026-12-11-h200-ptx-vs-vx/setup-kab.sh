#!/bin/bash
# A fresh 1x H200 box for the kernel-by-kernel PTX/Vx run (jkab.sh): the Vx 8b955de6e toolchain bundle (the version glm-vx pins), repo's venv
# (numpy etc., for write_rank_proxy) and env-8b95.sh. Resumable: each part is skipped when it is there.
set -u
D=$HOME/kab; cd $D
[[ -f repo/README.md ]] || { rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo; } || exit 1
if [[ ! -f vxtc-8b95/env.sh ]]; then
  sudo bash repo/scripts/pod_restore.sh vx-toolchain-8b955de6e.tar.zst $D/vxtc-8b95 > restore.log 2>&1 || { tail -n 3 restore.log; exit 1; }
  sudo chown -R "$USER": vxtc-8b95
fi
if ! repo/.venv/bin/python -c 'import glm_vx, numpy' 2> /dev/null; then
  python3 -c 'import ensurepip' 2> /dev/null || { sudo apt-get update -q > apt.log 2>&1; sudo DEBIAN_FRONTEND=noninteractive \
    apt-get install -y -q python3.12-venv >> apt.log 2>&1 || { tail -n 3 apt.log; exit 1; }; }
  rm -rf repo/.venv && python3 -m venv repo/.venv && repo/.venv/bin/pip install -q -e "repo[test]" > pip.log 2>&1 || { tail -n 3 pip.log; exit 1; }
fi
command -v z3 > /dev/null || { sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q z3 > apt-z3.log 2>&1 \
  || { sudo apt-get update -q >> apt-z3.log 2>&1 && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q z3 >> apt-z3.log 2>&1; } \
  || { tail -n 3 apt-z3.log; exit 1; }; }  # vxc's prover runs z3 (pod_restore installs only libz3)
cat > env-8b95.sh <<X
. $D/vxtc-8b95/env.sh
export PATH=$D/repo/.venv/bin:/usr/local/cuda/bin:\$PATH
export PYTHON=$D/repo/.venv/bin/python REPO_REV=kab-9f2a8b7 OMP_NUM_THREADS=8
X
. ./env-8b95.sh
echo "vxc: $($VXC --version)  z3: $(z3 --version)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
echo setup-ok
