#!/bin/bash
# On the H200, after j8b95.sh: the front end decoding the ids (front-detok) against main's engine that decodes in
# Python, both serving a 4-layer FP8 GLM-5.3 proxy on the GPU through glm-vx-front. Results in ~/glm-h200/jdetok.log.
set -u
D=$HOME/glm-h200; L=$D/jdetok.log; cd $D
. $D/env-8b95.sh
echo "start $(date -u +%T) $($VXC --version)" >> $L
build_tree() {  # DIR: the GPU kernels and the front end with the 8b95 toolchain
  ( cd $1 && bash gpu/build.sh && bash gpu/spawn/build.sh && \
    (cd front && VX_RUNTIME_DIR=$D/vxtc-8b95/lib VX_SHIMS_DIR=$D/vxtc-8b95/lib ./build.sh) ) > $1.build.log 2>&1
}
[ -x $D/repo/front/build/glm-vx-front ] || (cd $D/repo/front && VX_RUNTIME_DIR=$D/vxtc-8b95/lib VX_SHIMS_DIR=$D/vxtc-8b95/lib ./build.sh > $D/repo.front.log 2>&1)
echo "main front build rc=$? $(ls $D/repo/front/build/glm-vx-front 2>&1)" >> $L
rm -rf $D/repo-detok && mkdir -p $D/repo-detok && tar -xzf $D/repo-detok.tar.gz -C $D/repo-detok --strip-components=1
build_tree $D/repo-detok; echo "front-detok build rc=$? $(ls $D/repo-detok/front/build/glm-vx-front 2>&1)" >> $L
if [ ! -e $D/proxy4/proxy.json ]; then
  (cd $D/repo && $PYTHON -m validation.write_proxy --output $D/proxy4 --tokenizer-dir $D/glm-tokenizer --format fp8 --layers 4) > $D/proxy4.log 2>&1
  echo "proxy rc=$? $(du -sh $D/proxy4 | cut -f1)" >> $L
fi
serve() {  # TREE PORT LOG
  (cd $1 && setsid $PYTHON -m glm_vx.server --backend vx-gpu-resident --checkpoint $D/proxy4 \
     --tokenizer $D/proxy4/tokenizer.json --front $1/front/build/glm-vx-front --port $2 --max-context 4096 > $3 2>&1 &)
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:$2/health > /dev/null && return 0; sleep 5; done; return 1
}
for t in repo repo-detok; do
  port=$([ $t = repo ] && echo 8101 || echo 8102)
  serve $D/$t $port $D/serve-$t.log; echo "serve $t rc=$? $(date -u +%T)" >> $L
done
cd $D && $PYTHON -I $D/detok_compare.py 8101 8102 $D/detok-compare >> $L 2>&1; echo "compare rc=$?" >> $L
pkill -f '[g]lm_vx.server --backend vx-gpu-resident'; sleep 3; pkill -f '[g]lm-vx-front'
echo "JOB-DONE $(date -u +%T)" >> $L
