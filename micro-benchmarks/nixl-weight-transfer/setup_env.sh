#!/usr/bin/env bash
# Idempotent setup on top of
# public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04
# (the same image examples/training/grpo-verl uses). That image already has Neuron SDK 2.34
# (libnrt.so.1, /dev/neuronN) and EFA user-space libs (/opt/amazon/efa/lib/libfabric.so.1), but
# only a CPU-only torch 2.13.0+cpu and no torch_neuronx, no nixl. This adds torch_neuronx + nixl
# at the versions verl-hardware-plugin pins in compat/neuron.json
# (https://github.com/verl-project/verl-hardware-plugin/blob/2c3591439bdc77b0a0cb4ff37a9648bbfc42bda9/scripts/accelerators/neuron/setup_neuron_public.sh#L63-L70),
# with --system-site-packages so the existing torch 2.13.0+cpu is reused as-is.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

if [ ! -e /opt/venv/bin/python ]; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    ca-certificates curl libnuma-dev libhwloc15 python3-venv iproute2 >/dev/null

  # nixl's prebuilt LIBFABRIC plugin dlopens libcuda.so.1 even on a CPU/Neuron-only host (same
  # workaround as awsome-aws-neuron's grpo-verl setup.sh).
  if [ ! -e /opt/cuda-stubs/libcuda.so.1 ]; then
    curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb
    dpkg -i /tmp/cuda-keyring.deb >/dev/null
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends cuda-cudart-dev-12-6 >/dev/null
    install -d /opt/cuda-stubs
    ln -sfn /usr/local/cuda-12.6/targets/x86_64-linux/lib/stubs/libcuda.so /opt/cuda-stubs/libcuda.so.1
  fi

  python3 -m venv --system-site-packages /opt/venv
  /opt/venv/bin/pip install -q \
    --index-url https://pip.repos.neuron.amazonaws.com --extra-index-url https://pypi.org/simple \
    "torch-neuronx==2.13.3.1.53672+12cb4e6" "nixl==1.3.2" "nixl-cu12==1.3.2" "nvidia-cuda-runtime-cu12==12.9.79"
  echo "[SETUP] venv ready: $(/opt/venv/bin/python -c 'import torch, torch_neuronx, nixl_cu12; print(torch.__version__, torch_neuronx.__file__)')"
else
  echo "[SETUP] venv already present, skipping"
fi
