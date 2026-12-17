#!/usr/bin/env bash
# The pod's entry point: builds the environment, runs the plugin's launcher with the configuration of its
# Neuron guide (neuron_gsm8k.yaml) for two GRPO steps, and writes the result file.
set -uo pipefail
bash /opt/grpo/setup.sh || exit 1
ENV_ROOT=/work/neuron-env
export VIRTUAL_ENV="$ENV_ROOT/venv" PATH="$ENV_ROOT/venv/bin:$PATH"
export VERL_NEURON_PYTHON="$VIRTUAL_ENV/bin/python"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:/opt/aws/neuron/lib:/opt/aws/neuron/cuda-stubs:/opt/amazon/efa/lib:/opt/amazon/efa/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VERL_PLATFORM=aws TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=""
# The environment check imports the training engine, which the controller role refuses, so it runs first.
"$VERL_NEURON_PYTHON" /opt/plugin/scripts/accelerators/neuron/check_neuron_environment.py > /work/environment.json || exit 1
export VERL_NEURON_PROCESS_ROLE=controller
export VERL_LOGGING_LEVEL=INFO
# The plugin finds the EFA interface of a NeuronCore from a table of trn2.48xlarge PCI addresses. A pod sees only
# the interface the EFA device plugin gave it, so name that one.
# /sys/class/infiniband lists every interface of the node (sysfs is not per pod); the ones the pod may open are
# its /dev/infiniband/uverbs* devices.
ifaces=()
for dev in /dev/infiniband/uverbs*; do ifaces+=("$(cat /sys/class/infiniband_verbs/$(basename "$dev")/ibdev)"); done
[ "${#ifaces[@]}" -eq 1 ] && [ -n "${ifaces[0]}" ] || { echo "[ERROR] expected one EFA interface, found: ${ifaces[*]}"; exit 1; }
export FI_EFA_IFACE=${ifaces[0]}
# vLLM Neuron pins its worker CPUs to the EFA interface of the same trn2.48xlarge table and stops when that PCI
# address has none; the pinning is a CPU optimization, which its error message says to skip on such instances.
[ "${SKIP_EFA_AFFINITY:-1}" = 1 ] && export NEURON_SKIP_EFA_AFFINITY=1
echo "[GRPO] EFA interface $FI_EFA_IFACE, NeuronCores ${NEURON_RT_VISIBLE_CORES:-all}"
export DATA_DIR=/work/data MODEL_DIR=/work/model CONFIG_PATH=/opt/grpo CONFIG_NAME=neuron_gsm8k RUN_DIR=/work/run
# Ray counts one CPU per actor. With the trainer, the rollout replica, the task runner, the reward, agent-loop and
# load-balancer workers, the trn2.3xlarge's 12 vCPUs run out before the rollout's placement group is granted and
# the run waits forever; the actors are mostly idle, so Ray is told there are 32.
TRAIN_STEPS=${TRAIN_STEPS:-2}
# shellcheck disable=SC2086
bash /opt/plugin/scripts/accelerators/neuron/run_neuron.sh ray_kwargs.ray_init.num_cpus=32 \
  trainer.total_training_steps="$TRAIN_STEPS" ${VERL_OVERRIDES:-}
status=$?
"$VERL_NEURON_PYTHON" /opt/grpo/verl_result.py /work/run/train.log "$TRAIN_STEPS" /work/environment.json /work/result.json
"$VERL_NEURON_PYTHON" /opt/grpo/result_line.py /work/result.json /opt/grpo
echo "[GRPO] exit ${status}"
exit "$status"
