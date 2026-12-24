#!/usr/bin/env bash
# Installs verl with this example's Neuron patch and downloads the model.
# Usage: setup.sh <rollout|trainer>. The container's own torch, vLLM and Ray versions are kept as constraints.
set -euo pipefail
VERL_REPO=https://github.com/verl-project/verl.git
VERL_COMMIT=bb7ae42ac4a935d43973ac60b1470db97e08dc49

pip freeze | grep -iE '^(torch|torch-neuronx|torch-xla|numpy|vllm|vllm-neuron|ray)==' > /tmp/constraints.txt
git clone --quiet "$VERL_REPO" /opt/verl
git -C /opt/verl checkout --quiet "$VERL_COMMIT"
git -C /opt/verl apply /opt/grpo/verl-neuron.patch
cd /opt/verl
pip install --quiet -c /tmp/constraints.txt -c "/opt/grpo/constraints-$1.txt" \
  accelerate codetiming datasets dill hydra-core pandas peft "pyarrow>=19.0.0" pylatexenc "ray[default]==2.60.1" \
  "tensordict>=0.8.0,<=0.14.3,!=0.9.0" torchdata uvicorn fastapi latex2sympy2_extended math_verify packaging \
  orjson cachetools pyzmq msgspec cbor2 openai uvloop py-cpuinfo partial_json_parser numba TransferQueue==0.1.12 \
  openai_harmony xgrammar pybase64 watchfiles pybind11
# verl declares a Python range that excludes the containers' Python 3.14.
pip install --quiet --no-deps --ignore-requires-python -e .
if [ "$1" = trainer ]; then
  # The trainer imports vLLM's config types; the Neuron PyTorch image has no vLLM.
  pip install --quiet --no-deps vllm==0.33.0 transformers==5.18.0
  python3 -c 'import verl.workers.rollout.vllm.vllm_async_server, verl.workers.engine_workers'
  # Without a Neuron device verl's Neuron platform turns into no-ops and the actor would run on the host.
  python3 -c 'from verl.plugin.platform.platform_neuron import PlatformNeuron as P; assert P().is_available() and P().device_count() > 0, "no Neuron device"'
  echo neuron > /work/trainer.device
else
  python3 -c 'import verl.workers.rollout.vllm.utils.neuron_worker_extension'
fi
# Ray may place the data loader on either pod, so both pods prepare the dataset.
# verl's script loads openai/gsm8k without a revision; pin it by passing one to every load.
python3 -c "
import datasets, functools, runpy, sys
datasets.load_dataset = functools.partial(datasets.load_dataset, revision='740312add88f781978c0658806c59bc2815b9866')
sys.argv = ['gsm8k.py', '--local_save_dir', '/work/data/gsm8k']
runpy.run_path('examples/data_preprocess/gsm8k.py', run_name='__main__')"
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', revision='${MODEL_REVISION}', local_dir='/work/model')"
echo "[SETUP] verl ready for the $1"
# The installed packages; constraints-<side>.txt is made from these lines of a verified run.
pip freeze | sed "s/^/[FREEZE $1] /"
