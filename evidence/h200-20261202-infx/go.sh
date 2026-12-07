#!/bin/bash
# Entry point on glm-h200-8w (fresh ubuntu24.04-cuda13.0, 8x H200), run from ~/glm-h200 after the files are copied
# there; safe to rerun after a preemption (every step below is resumable):
#   apt once; the GLM-5.3 download (dl.sh) and the InferenceX client's venv (infx-install.sh) in the background;
#   setup.sh; then builds.sh, j4443.sh (Vx #4443's GPU check) and jinfx.sh (the benchmarks), each detached.
set -u
D=$HOME/glm-h200; cd $D
sudo dpkg --configure -a > /dev/null 2>&1   # an apt run a preemption cut
if [[ ! -e .apt-ok ]]; then
  sudo apt-get update -qq > /dev/null 2>&1
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd python3.12-venv python3-dev z3 > apt.log 2>&1 && touch .apt-ok
fi
pgrep -f '[d]l\.sh' > /dev/null || setsid nohup bash dl.sh >> dl.out 2>&1 < /dev/null &
pgrep -f '[i]nfx-install\.sh' > /dev/null || setsid nohup bash infx-install.sh >> infx-install.out 2>&1 < /dev/null &
bash setup.sh >> setup.out 2>&1
grep -q setup-ok setup.out || { echo "setup failed: $(tail -n 3 setup.out | tr '\n' ' ')" >> jinfx.log; exit 1; }
pgrep -f '[b]uilds\.sh' > /dev/null || setsid nohup bash builds.sh >> builds.out 2>&1 < /dev/null &
pgrep -f '[j]4443\.sh' > /dev/null || setsid nohup bash j4443.sh >> j4443.out 2>&1 < /dev/null &
pgrep -f '[j]infx\.sh' > /dev/null || setsid nohup bash jinfx.sh >> jinfx.out 2>&1 < /dev/null &
echo "go: started $(date -u +%T)"
