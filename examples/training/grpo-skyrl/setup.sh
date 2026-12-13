#!/usr/bin/env bash
# Installs SkyRL with this example's Neuron patch into the running container.
# Usage: setup.sh <rollout|trainer>. The container's own torch, vLLM and Ray versions are kept as constraints.
set -euo pipefail
SKYRL_REPO=https://github.com/NovaSky-AI/SkyRL.git
SKYRL_COMMIT=221519405c9870ad8aa8ad145e355eee24794a89

pip freeze | grep -iE '^(torch|torch-neuronx|torch-xla|numpy|vllm|vllm-neuron|transformers|ray)==' > /tmp/constraints.txt
git clone --quiet "$SKYRL_REPO" /opt/SkyRL
git -C /opt/SkyRL checkout --quiet "$SKYRL_COMMIT"
git -C /opt/SkyRL apply /opt/grpo/skyrl-neuron.patch
cd /opt/SkyRL
pip install --quiet -c /tmp/constraints.txt -c "/opt/grpo/constraints-$1.txt" \
  datasets pillow rich safetensors tokenizers typer peft==0.21.0 hf_transfer cloudpathlib zstandard xxhash \
  loguru tqdm tensorboard func_timeout hydra-core==1.3.4 accelerate torchdata omegaconf "ray[default]==2.60.1" \
  "grpcio-reflection<1.82" tensordict jaxtyping polars fastapi "orjson>=3.11.9" "pybase64>=1.4.2" uvicorn httpx \
  wandb cachetools cbor2 py-cpuinfo msgspec numba openai openai_harmony partial_json_parser uvloop xgrammar pyzmq
# SkyRL declares a Python range that excludes the containers' Python 3.14.
pip install --quiet --no-deps --ignore-requires-python -e . -e ./skyrl-gym
if [ "$1" = trainer ]; then
  # The trainer imports vLLM's config and weight-transfer types; the Neuron PyTorch image has no vLLM.
  pip install --quiet --no-deps vllm==0.33.0
  # The HTTP inference client imports vLLM's router even when it talks to an external server.
  pip install --quiet -c /tmp/constraints.txt -c "/opt/grpo/constraints-$1.txt" vllm-router==0.1.14
  python3 -c 'import skyrl.train.entrypoints.main_base, skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker, skyrl.backends.skyrl_train.inference_servers.setup'
fi
python3 - "$1" <<'PY'
import sys

from skyrl.backends.skyrl_train.utils.device import device_type

print("[SETUP] SkyRL device:", device_type())
if sys.argv[1] == "trainer":
    open("/work/trainer.device", "w").write(device_type())
# Without a Neuron device SkyRL falls back to another device type and would not train on Trainium.
if sys.argv[1] == "trainer" and device_type() != "neuron":
    sys.exit("[SETUP] the trainer has no Neuron device")
PY
# The installed packages; constraints-<side>.txt is made from these lines of a verified run.
pip freeze | sed "s/^/[FREEZE $1] /"
