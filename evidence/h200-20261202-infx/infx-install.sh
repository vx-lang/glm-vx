#!/bin/bash
# SemiAnalysis InferenceX's benchmark client (inferencex-e2e/infx/bench_serving at InferenceX b4e8310398f2, with
# infx-client.patch: no "logprobs": null field) in ~/glm-h200/infx-client, and a venv with its dependencies in
# ~/glm-h200/infx-venv. INFX-OK or INFX-FAILED in infx-install.log.
set -u
D=$HOME/glm-h200; cd $D; L=$D/infx-install.log
until [[ -e .apt-ok ]]; do sleep 5; done
[[ -d infx-client/infx/bench_serving ]] || tar -xzf infx-client.tar.gz
if infx-venv/bin/python -c 'import transformers, aiohttp, tqdm, numpy, huggingface_hub' 2> /dev/null; then echo "INFX-OK (before)" >> $L; exit 0; fi
rm -rf infx-venv && python3 -m venv infx-venv && infx-venv/bin/pip install -q transformers aiohttp tqdm numpy huggingface_hub > infx-venv.log 2>&1 \
  && infx-venv/bin/python -c 'import transformers; print("transformers", transformers.__version__)' >> infx-venv.log 2>&1
rc=$?; [[ $rc == 0 ]] && echo "INFX-OK $(tail -n 1 infx-venv.log)" >> $L || echo "INFX-FAILED rc=$rc $(tail -n 2 infx-venv.log | tr '\n' ' ')" >> $L
