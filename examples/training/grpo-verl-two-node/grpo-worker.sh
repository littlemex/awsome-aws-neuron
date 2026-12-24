#!/usr/bin/env bash
# The rollout pod's entry point for the two-node variant of examples/training/verl/colocated: builds the
# same environment setup.sh builds for the single-node example, joins the Ray cluster grpo-head.sh
# starts, and starts sshd so the head pod can read this pod's EFA hardware counters before and after
# the run -- the same technique micro-benchmarks/nccom-test-efa/worker.sh uses to let its launcher
# read the worker's counters, with a fresh keypair scoped to this run (see kubernetes/*.yaml).
# This pod prints no "[RESULT]" line; the head Job's pod carries the evidence.
set -uo pipefail
bash /opt/grpo/setup.sh || exit 1
ENV_ROOT=/work/neuron-env
export VIRTUAL_ENV="$ENV_ROOT/venv" PATH="$ENV_ROOT/venv/bin:$PATH"
export VERL_NEURON_PYTHON="$VIRTUAL_ENV/bin/python"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:/opt/aws/neuron/lib:/opt/aws/neuron/cuda-stubs:/opt/amazon/efa/lib:/opt/amazon/efa/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VERL_PLATFORM=aws TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS=""
# The environment check imports the training engine, which the controller role refuses, so it runs first.
"$VERL_NEURON_PYTHON" /opt/plugin/scripts/accelerators/neuron/check_neuron_environment.py > /work/environment.json || exit 1

# Name this pod's own EFA interface(s) from its uverbs devices, as grpo.sh of the single-node
# example does. A TP<=2 pod (GRPO_NEURON_DEVICES=1, today's default) has exactly one; setting
# FI_EFA_IFACE once here, globally, is correct for it (every Ray worker subprocess inherits it,
# and there is nothing else to pick between). A TP>=4 pod (more than one Neuron device, so more
# than one EFA) must NOT set one global FI_EFA_IFACE: each Ray worker process serves a different
# NeuronCore on a different Neuron device, and this pod's other EFA interfaces would sit unused if
# every core funneled its weight-sync traffic through the same one. Leaving FI_EFA_IFACE unset lets
# nixl_transport.py's efa_interface() pick each core's own nearest EFA among the ones this pod
# actually has (see that function's own comment for why it no longer uses a fixed address table).
ifaces=()
for dev in /dev/infiniband/uverbs*; do
  [ -e "$dev" ] && ifaces+=("$(cat "/sys/class/infiniband_verbs/$(basename "$dev")/ibdev")")
done
[ "${#ifaces[@]}" -ge 1 ] || { echo "[ERROR] expected at least one EFA interface, found none"; exit 1; }
if [ "${#ifaces[@]}" -eq 1 ]; then
  export FI_EFA_IFACE=${ifaces[0]}
  echo "[WORKER] EFA interface $FI_EFA_IFACE on ${NODE_NAME:-unknown}"
else
  echo "[WORKER] ${#ifaces[@]} EFA interfaces on ${NODE_NAME:-unknown}: ${ifaces[*]} (FI_EFA_IFACE left unset; each core picks its own)"
fi
export NEURON_SKIP_EFA_AFFINITY=1
export NEURON_RT_MAP_HBM=1 NEURON_RT_ENABLE_P2P=0 FI_EFA_ENABLE_SHM_TRANSFER=0
export NEURON_LOGICAL_NC_CONFIG=${NEURON_LOGICAL_NC_CONFIG:-2} TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
# Two logical NeuronCores per requested Neuron device (the same ratio grpo-head.sh's "ray start"
# comment below has always used for GRPO_NEURON_DEVICES=1 -> 2 cores): count this pod's own
# /dev/neuron* files rather than take a device count on faith, so a mismatch between what was
# requested and what Kubernetes actually handed this pod fails loudly instead of silently.
neuron_devices=$(compgen -G "/dev/neuron[0-9]*" | wc -l)
neuron_cores=$((neuron_devices * 2))
# The rollout engine the head schedules onto this node loads actor_rollout_ref.model.path from this
# pod's own local filesystem (setup.sh downloaded its own copy above), and some of neuron_gsm8k.yaml's
# fields (e.g. prometheus.served_model_name) interpolate ${oc.env:MODEL_DIR} lazily in whichever
# process touches them -- which can be a Ray worker this node's own raylet spawns. "ray start" below
# must see these in its own environment so that such a worker inherits them; the plugin's
# public_runtime_env() env_vars (applied once, cluster-wide, by the head's ray.init()) do not carry
# them, only the hardware-generic settings already exported above.
export DATA_DIR=/work/data MODEL_DIR=/work/model CONFIG_PATH=/opt/grpo CONFIG_NAME=neuron_gsm8k RUN_DIR=/work/run

mkdir -p ~/.ssh /var/run/sshd
install -m 600 /etc/grpo-two-node-ssh/id_ed25519.pub ~/.ssh/authorized_keys
ssh-keygen -A >/dev/null 2>&1
# An SSH session does not inherit the container's environment; hand it over through
# ~/.ssh/environment, as worker.sh of micro-benchmarks/nccom-test-efa does.
env | grep -E '^[A-Za-z_][A-Za-z0-9_]*=' | grep -vE '^(HOME|PWD|SHLVL|_|HOSTNAME|TERM)=' > ~/.ssh/environment
echo "${NODE_NAME:-}" > /tmp/node-name
/usr/sbin/sshd -D -o PermitUserEnvironment=yes &
sshd_pid=$!
echo "[WORKER] sshd started (pid $sshd_pid)"

export RAY_USAGE_STATS_ENABLED=0
RAY_HEAD_ADDR=${RAY_HEAD_ADDR:?set RAY_HEAD_ADDR to <head-service>:6379}
echo "[WORKER] joining the Ray cluster at $RAY_HEAD_ADDR with $neuron_cores neuron_cores ($neuron_devices Neuron device(s))"
deadline=$((SECONDS + 300))
until ray start --address="$RAY_HEAD_ADDR" --resources="{\"neuron_cores\": $neuron_cores}" --num-cpus=16 --disable-usage-stats; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "[WORKER] could not join the Ray cluster at $RAY_HEAD_ADDR within 300s"
    kill "$sshd_pid" 2>/dev/null
    exit 1
  fi
  sleep 5
done
echo "[WORKER] joined the Ray cluster; waiting up to ${GRPO_WORKER_TIMEOUT:-1700}s for the head to signal done"

deadline=$((SECONDS + ${GRPO_WORKER_TIMEOUT:-1700}))
while [ ! -f /tmp/grpo-two-node-done ] && [ "$SECONDS" -lt "$deadline" ]; do
  sleep 5
done
if [ -f /tmp/grpo-two-node-done ]; then
  echo "[WORKER] the head signaled done; exiting 0"
  status=0
else
  echo "[WORKER] timed out waiting for the head; exiting 1"
  status=1
fi
# If rollout (vLLM Neuron) was scheduled onto this pod instead of the head's, worker_extension.py's
# own recv_timing/checksum_timing lines land here; see grpo-head.sh's matching comment.
[ -s /tmp/grpo-recv-timing.jsonl ] && { echo "[RECV_TIMING_DUMP worker]"; cat /tmp/grpo-recv-timing.jsonl; }
ray stop --force >/dev/null 2>&1
kill "$sshd_pid" 2>/dev/null
exit "$status"
