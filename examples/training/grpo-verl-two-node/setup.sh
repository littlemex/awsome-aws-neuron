#!/usr/bin/env bash
# Builds the environment of verl's Neuron backend inside the pod, following the plugin's Neuron guide
# (docs/accelerators/neuron/README.md of verl-hardware-plugin at PLUGIN_COMMIT): the plugin's own installer
# creates one Python 3.12 environment with verl v0.10.0, TorchTitan Neuron and vLLM Neuron at the revisions of
# its compat/neuron.json. verl itself is not changed. Then the GSM8K data and the model are prepared.
#
# Copy of examples/training/verl/colocated/setup.sh for the two-node example, with one addition: openssh
# (client and server), which grpo-head.sh and grpo-worker.sh use the same way
# micro-benchmarks/nccom-test-efa/launcher.sh and worker.sh do, to read the other pod's EFA hardware
# counters before and after the run.
set -euo pipefail
PLUGIN_REPO=https://github.com/verl-project/verl-hardware-plugin.git
PLUGIN_COMMIT=85af1ca447bef16f869ab0be5b0c569b153abe4e
UV_VERSION=0.11.14
EFA_INSTALLER_VERSION=1.51.0
DATASET_REVISION=740312add88f781978c0658806c59bc2815b9866
export ENV_ROOT=/work/neuron-env

# The Neuron runtime pins host memory and EFA registers it; both need an unlimited memlock limit.
[ "$(ulimit -l)" = unlimited ] || { echo "[ERROR] memlock limit is $(ulimit -l), not unlimited"; exit 1; }
ls /dev/infiniband/uverbs* >/dev/null 2>&1 || { echo "[ERROR] no EFA device in the pod; request vpc.amazonaws.com/efa"; exit 1; }

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends ca-certificates curl git gnupg libnuma-dev openssh-client openssh-server >/dev/null

# EFA user space (libfabric). The node carries the EFA kernel driver; --skip-kmod installs only the libraries.
if [ ! -e /opt/amazon/efa/lib/libfabric.so.1 ]; then
  curl -fsSL "https://efa-installer.amazonaws.com/aws-efa-installer-${EFA_INSTALLER_VERSION}.tar.gz" | tar -xz -C /tmp
  (cd /tmp/aws-efa-installer && ./efa_installer.sh --yes --skip-kmod --skip-limit-conf --no-verify --skip-mpi --skip-plugin >/dev/null)
fi

# NIXL's CUDA 12 build loads libcuda.so.1 although nothing runs on CUDA; the plugin's guide links the driver stub.
if [ ! -e /opt/aws/neuron/cuda-stubs/libcuda.so.1 ]; then
  curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb
  dpkg -i /tmp/cuda-keyring.deb >/dev/null
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends cuda-cudart-dev-12-6 >/dev/null
  install -d /opt/aws/neuron/cuda-stubs
  ln -sfn /usr/local/cuda-12.6/targets/x86_64-linux/lib/stubs/libcuda.so /opt/aws/neuron/cuda-stubs/libcuda.so.1
fi

curl -fsSL "https://astral.sh/uv/${UV_VERSION}/install.sh" | env UV_NO_MODIFY_PATH=1 sh >/dev/null
export PATH="$HOME/.local/bin:$PATH"

git init -q /opt/plugin
git -C /opt/plugin fetch -q --depth 1 "$PLUGIN_REPO" "$PLUGIN_COMMIT"
git -C /opt/plugin checkout -q --detach FETCH_HEAD
# At PLUGIN_COMMIT the installer and the environment check pin TransferQueue 0.1.11, while verl v0.10.0's
# verl-core extra requires TransferQueue>=0.1.12, so the installer cannot resolve. Move both pins to 0.1.12.
sed -i 's/TransferQueue==0\.1\.11/TransferQueue==0.1.12/' /opt/plugin/scripts/accelerators/neuron/setup_neuron_public.sh
sed -i 's/"TransferQueue": "0\.1\.11"/"TransferQueue": "0.1.12"/' /opt/plugin/scripts/accelerators/neuron/check_neuron_environment.py
grep -q 'TransferQueue==0.1.12' /opt/plugin/scripts/accelerators/neuron/setup_neuron_public.sh \
  && grep -q '"TransferQueue": "0.1.12"' /opt/plugin/scripts/accelerators/neuron/check_neuron_environment.py \
  || { echo "[ERROR] the TransferQueue pins of the plugin moved; revisit setup.sh"; exit 1; }
# vllm-neuron 0.32.0.1.3.0 rejects sampled (temperature > 0) requests when the V1 runner uses its CPU sampler, before
# the plugin's own CPU sampler, which replaces that sampler on every worker, sees them. GRPO samples at temperature 1.0,
# so every rollout request is rejected with HTTP 400. The patch turns that guard off in the plugin's rollout server.
git -C /opt/plugin apply /opt/grpo/verl-hardware-plugin-sampler.patch
# Adds [TAI-TIMING] logger.info lines to checkpoint_engine.py, nixl_transport.py and
# worker_extension.py (verl-hardware-plugin-timing.patch), or the same lines plus one or more
# fixes to the receiver's device->host round trip that those logs measured as the dominant
# per-byte cost of the whole sync (verl-hardware-plugin-timing-fixed.patch,
# verl-hardware-plugin-timing-fixed2.patch; see each patch's own comments), or fixed2 plus a
# rewrite of nixl_transport.py's efa_interface() to discover this Pod's own Neuron/EFA topology
# from neuron-ls/sysfs instead of a node-wide, minor-number-indexed table that breaks once a Pod
# has only some of a node's 16 Neuron devices and EFA interfaces, needed for GRPO_NEURON_DEVICES>1
# (verl-hardware-plugin-timing-fixed2-efa.patch; see that patch's efa_interface() comment). None
# of these changes which tensor is sent or where it ends up, so any is safe to apply on every run
# of this example; GRPO_TIMING_VARIANT selects which (plain timing instrumentation by default,
# matching every earlier result in results/verl-scale/).
: "${GRPO_TIMING_VARIANT:=timing}"
git -C /opt/plugin apply "/opt/grpo/verl-hardware-plugin-${GRPO_TIMING_VARIANT}.patch"
# The installer ends with an import check of the training engine. It needs the settings the guide sets only
# after installation: venv/lib on LD_LIBRARY_PATH (TorchXLA links against the libpython3.12.so the installer
# puts there), and no vLLM plugin and no automatic torch device backend, which would load vLLM Neuron's runtime
# beside the training runtime in that one process.
LD_LIBRARY_PATH="$ENV_ROOT/venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" VLLM_PLUGINS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  bash /opt/plugin/scripts/accelerators/neuron/setup_neuron_public.sh "$ENV_ROOT" > /work/setup-env.log 2>&1 \
  || { tail -50 /work/setup-env.log; exit 1; }
PY="$ENV_ROOT/venv/bin/python"

# The model and verl's own GSM8K preprocessing, both pinned. verl's script loads openai/gsm8k without a
# revision; the revision is passed to every load.
# The guide's settings for data preparation: the controller role, no vLLM plugin, no automatic device backend.
export VERL_PLATFORM=aws VERL_NEURON_PROCESS_ROLE=controller VLLM_PLUGINS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export LD_LIBRARY_PATH="$ENV_ROOT/venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_HF_REPO:-Qwen/Qwen3-0.6B}', revision='${MODEL_REVISION}', local_dir='/work/model')"
"$PY" -c "
import datasets, functools, runpy, sys
datasets.load_dataset = functools.partial(datasets.load_dataset, revision='${DATASET_REVISION}')
sys.argv = ['gsm8k.py', '--local_save_dir', '/work/data']
runpy.run_path('${ENV_ROOT}/sources/verl/examples/data_preprocess/gsm8k.py', run_name='__main__')"
echo "[SETUP] verl's Neuron backend is installed"
