#!/bin/bash
# glm-vx main (cabed44, repo-main.tar.gz) with its venv, the Vx 8b955de6e toolchain bundle (the version glm-vx pins),
# and env-8b95.sh. Resumable: each part is skipped when it is there.
set -u
D=$HOME/glm-h200; cd $D
[[ -f repo/README.md ]] || { rm -rf repo && tar -xzf repo-main.tar.gz; } || exit 1
if [[ ! -f vxtc-8b95/env.sh ]]; then
  sudo bash repo/scripts/pod_restore.sh vx-toolchain-8b955de6e.tar.zst $D/vxtc-8b95 > restore.log 2>&1 || { tail -n 3 restore.log; exit 1; }
  sudo chown -R "$USER": vxtc-8b95
fi
if ! repo/.venv/bin/python -c 'import glm_vx, numpy' 2> /dev/null; then
  rm -rf repo/.venv && python3 -m venv repo/.venv && repo/.venv/bin/pip install -q -e "repo[test]" > pip.log 2>&1 || { tail -n 3 pip.log; exit 1; }
fi
cat > env-8b95.sh <<X
. $D/vxtc-8b95/env.sh
export PATH=$D/repo/.venv/bin:/usr/local/cuda/bin:\$PATH
export PYTHON=$D/repo/.venv/bin/python REPO_REV=cabed44 OMP_NUM_THREADS=8
X
. ./env-8b95.sh
echo "vxc: $($VXC --version)  z3: $(z3 --version)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
nvidia-smi topo -m | head -10
echo setup-ok
