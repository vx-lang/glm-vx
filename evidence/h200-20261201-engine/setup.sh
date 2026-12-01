#!/bin/bash
# On glm-h200-8gpu (fresh ubuntu24.04-cuda13.0): the Vx 8b955de6e toolchain bundle, z3, the vx-engine tree with its
# venv, and env-8b95.sh. Run from ~/glm-h200 after the bundle, repo-vx-engine.tar.gz, the prompts and glm-tokenizer/ are
# copied there.
set -euo pipefail
D=$HOME/glm-h200; cd $D
rm -rf repo && tar -xzf repo-vx-engine.tar.gz
sudo apt-get update -qq > /dev/null 2>&1
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd python3.12-venv python3-dev z3 > apt.log 2>&1
sudo bash repo/scripts/pod_restore.sh vx-toolchain-8b955de6e.tar.zst $D/vxtc-8b95 > restore.log 2>&1
sudo chown -R "$USER": vxtc-8b95
python3 -m venv repo/.venv && repo/.venv/bin/pip install -q -e "repo[test]" > pip.log 2>&1
cat > env-8b95.sh <<X
. $D/vxtc-8b95/env.sh
export PATH=$D/repo/.venv/bin:/usr/local/cuda/bin:\$PATH
export PYTHON=$D/repo/.venv/bin/python REPO_REV=18f5166 OMP_NUM_THREADS=8
X
. ./env-8b95.sh
echo "vxc: $($VXC --version)  z3: $(z3 --version)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
nvidia-smi topo -m | head -10
echo "nccl: $(ldconfig -p | grep -c 'libnccl\.so\.2 ') system copies"
echo setup-ok
