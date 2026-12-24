#!/usr/bin/env bash
# The trainer pod's entry point for the two-node variant of examples/training/verl/colocated: builds the
# same environment setup.sh builds for the single-node example, starts the head of a two-node Ray
# cluster, waits for the rollout pod (grpo-worker.sh) to join it and to accept SSH, runs the
# plugin's launcher by hand, reads both pods' EFA hardware counters before and after the run over
# SSH (the same technique micro-benchmarks/nccom-test-efa/launcher.sh uses), and writes the result
# file for ../../../common/result_line.py.
#
# "By hand": the plugin's own launcher, scripts/accelerators/neuron/run_neuron.sh, calls
# verl.trainer.main_ppo with no ray_kwargs.ray_init.address, so verl's own ray.init() starts a new,
# local, single-node Ray instance embedded in that process -- the single-node example's trainer and
# rollout actors land on the one Ray node this makes. run_neuron.sh also refuses to run when a
# raylet is already active on the host, which this pod's "ray start --head" below starts on purpose.
# Everything below the Ray/SSH setup is run_neuron.sh's own body (same env vars, same final
# command), with one change: ray_kwargs.ray_init.address=auto, so verl's ray.init() joins the
# two-node cluster already running instead of starting its own.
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

# Name this pod's own EFA interface(s) from its uverbs devices, as grpo.sh of the single-node
# example does. See grpo-worker.sh's matching comment: only a TP<=2 pod (exactly one EFA) sets one
# global FI_EFA_IFACE; a TP>=4 pod leaves it unset so each core's own NixlEndpoint construction
# picks its own nearest EFA (nixl_transport.py's efa_interface()).
ifaces=()
for dev in /dev/infiniband/uverbs*; do
  [ -e "$dev" ] && ifaces+=("$(cat "/sys/class/infiniband_verbs/$(basename "$dev")/ibdev")")
done
[ "${#ifaces[@]}" -ge 1 ] || { echo "[ERROR] expected at least one EFA interface, found none"; exit 1; }
HEAD_IBDEVS=("${ifaces[@]}")
if [ "${#ifaces[@]}" -eq 1 ]; then
  export FI_EFA_IFACE=${ifaces[0]}
  echo "[HEAD] EFA interface $FI_EFA_IFACE on ${NODE_NAME:-unknown}"
else
  echo "[HEAD] ${#ifaces[@]} EFA interfaces on ${NODE_NAME:-unknown}: ${ifaces[*]} (FI_EFA_IFACE left unset; each core picks its own)"
fi
export NEURON_SKIP_EFA_AFFINITY=1
export DATA_DIR=/work/data MODEL_DIR=/work/model CONFIG_PATH=/opt/grpo CONFIG_NAME=neuron_gsm8k RUN_DIR=/work/run
# Two logical NeuronCores per requested Neuron device; see grpo-worker.sh's matching comment.
neuron_devices=$(compgen -G "/dev/neuron[0-9]*" | wc -l)
neuron_cores=$((neuron_devices * 2))

mkdir -p ~/.ssh
install -m 600 /etc/grpo-two-node-ssh/id_ed25519 ~/.ssh/id_ed25519
SSH=(ssh -i ~/.ssh/id_ed25519 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5)
WORKER_HOST=${GRPO_WORKER_HOST:?set GRPO_WORKER_HOST to the worker Service name}

export RAY_USAGE_STATS_ENABLED=0
echo "[HEAD] starting the Ray head with $neuron_cores neuron_cores ($neuron_devices Neuron device(s), the trainer's tensor_model_parallel_size)"
ray start --head --port=6379 --dashboard-host=0.0.0.0 --num-cpus=16 --resources="{\"neuron_cores\": $neuron_cores}" --disable-usage-stats \
  || { echo "[ERROR] ray start --head failed"; exit 1; }

echo "[HEAD] waiting for $WORKER_HOST to accept SSH"
deadline=$((SECONDS + 300))
until "${SSH[@]}" "$WORKER_HOST" true 2>/dev/null; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "[HEAD] $WORKER_HOST did not accept SSH within 300s; continuing so the run's own error is recorded"
    break
  fi
  sleep 5
done
WORKER_NODE=$("${SSH[@]}" "$WORKER_HOST" 'cat /tmp/node-name' 2>/dev/null || true)
mapfile -t WORKER_IBDEVS < <("${SSH[@]}" "$WORKER_HOST" "bash /opt/grpo/efa_iface.sh" 2>/dev/null || true)
echo "[HEAD] head EFA(s) ${HEAD_IBDEVS[*]} on ${NODE_NAME:-unknown}, worker EFA(s) ${WORKER_IBDEVS[*]:-none} on $WORKER_NODE"

echo "[HEAD] waiting for the worker to join the Ray cluster"
deadline=$((SECONDS + 300))
while true; do
  nodes=$("$VERL_NEURON_PYTHON" -c "
import ray
ray.init(address='auto', logging_level='ERROR')
print(len([n for n in ray.nodes() if n['Alive']]))
ray.shutdown()
" 2>/dev/null)
  nodes=${nodes:-0}
  if [ "$nodes" -ge 2 ] 2>/dev/null; then
    break
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "[ERROR] the worker did not join the Ray cluster within 300s (alive nodes: $nodes)"
    exit 1
  fi
  sleep 5
done
echo "[HEAD] the Ray cluster has at least 2 live nodes"

HEAD_BEFORE=$(bash /opt/grpo/hw_counters.sh "${HEAD_IBDEVS[@]}")
WORKER_BEFORE=$([ "${#WORKER_IBDEVS[@]}" -ge 1 ] && "${SSH[@]}" "$WORKER_HOST" "bash /opt/grpo/hw_counters.sh ${WORKER_IBDEVS[*]}" 2>/dev/null || true)

# From here down this is run_neuron.sh's own body (see the header comment above).
export NEURON_RT_MAP_HBM=1 NEURON_RT_ENABLE_P2P=0 FI_EFA_ENABLE_SHM_TRANSFER=0
export NEURON_LOGICAL_NC_CONFIG=${NEURON_LOGICAL_NC_CONFIG:-2} TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export NKI_COMPILE_CACHE_URL=${NKI_COMPILE_CACHE_URL:-"$ENV_ROOT/nki-cache"}
export LD_LIBRARY_PATH="$ENV_ROOT/venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
runtime_overrides=$("$VERL_NEURON_PYTHON" - <<'PY'
import json
import sys
from contextlib import redirect_stdout
with redirect_stdout(sys.stderr):
    from verl_hardware_plugin.accelerators.neuron.runtime import public_runtime_env
    runtime = public_runtime_env()
print("ray_kwargs.ray_init.runtime_env.py_executable=" + json.dumps(runtime["py_executable"]))
for name, value in runtime["env_vars"].items():
    print("++ray_kwargs.ray_init.runtime_env.env_vars." + name + "=" + json.dumps(value))
PY
)
mapfile -t public_overrides <<< "$runtime_overrides"
export RUN_DIR=${RUN_DIR:-/work/run}
mkdir -p "$RUN_DIR"
cd "$RUN_DIR"
#   Unlike run_neuron.sh's own ray.init() (which starts a new local cluster and needs
#   ray_kwargs.ray_init.num_cpus=32 because the trn2.3xlarge's 12 vCPUs are not enough), ray.init()
#   with address=auto joins the cluster the "ray start" calls above already sized (--num-cpus=16 on
#   each pod); Ray refuses num_cpus/num_gpus together with an existing-cluster address.
GRPO_STEPS=2
# GRPO_BUCKET_MB (optional, set by run.sh's --pass-env): overrides the weight-sync bucket size for
# a bucket-size sensitivity run, instead of neuron_gsm8k.yaml's own 64.
bucket_override=()
[ -n "${GRPO_BUCKET_MB:-}" ] && bucket_override=("actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=${GRPO_BUCKET_MB}")
# GRPO_ROLLOUT_OVERRIDES (optional, set by run.sh): extra space-separated Hydra overrides. Despite
# the name this is any Hydra override, not only actor_rollout_ref.rollout.*: the original use was a
# one-setting-at-a-time rollout/vLLM config sweep (tensor_model_parallel_size, enable_sleep_mode,
# free_cache_engine, max_num_seqs, max_model_len), and it is reused for a GRPO_NEURON_DEVICES>1 run
# to raise every TP-sized setting neuron_gsm8k.yaml hardcodes at 2 together (rollout's own
# tensor_model_parallel_size and n_gpus_per_node, the trainer's torchtitan tensor_parallel_size on
# both actor and ref, and top-level trainer.n_gpus_per_node) -- all without a dedicated env var per
# setting.
read -r -a rollout_overrides <<< "${GRPO_ROLLOUT_OVERRIDES:-}"
"$VERL_NEURON_PYTHON" -m verl.trainer.main_ppo \
    --config-path "$CONFIG_PATH" --config-name "$CONFIG_NAME" \
    trainer.default_local_dir="$RUN_DIR/checkpoints" "${public_overrides[@]}" "${bucket_override[@]}" \
    "${rollout_overrides[@]}" \
    "++ray_kwargs.ray_init.address=auto" 2>&1 | tee "$RUN_DIR/train.log"
status=${PIPESTATUS[0]}

HEAD_AFTER=$(bash /opt/grpo/hw_counters.sh "${HEAD_IBDEVS[@]}")
WORKER_AFTER=$([ "${#WORKER_IBDEVS[@]}" -ge 1 ] && "${SSH[@]}" "$WORKER_HOST" "bash /opt/grpo/hw_counters.sh ${WORKER_IBDEVS[*]}" 2>/dev/null || true)
"${SSH[@]}" "$WORKER_HOST" 'touch /tmp/grpo-two-node-done' 2>/dev/null \
  || echo "[HEAD] could not signal the worker over SSH; it will time out on its own"

"$VERL_NEURON_PYTHON" /opt/grpo/grpo_two_node_result.py "$RUN_DIR/train.log" "$GRPO_STEPS" /work/environment.json \
  --head-before "$HEAD_BEFORE" --head-after "$HEAD_AFTER" \
  --worker-before "$WORKER_BEFORE" --worker-after "$WORKER_AFTER" \
  --head-node "${NODE_NAME:-}" --worker-node "$WORKER_NODE" \
  --out /work/result.json
"$VERL_NEURON_PYTHON" /opt/grpo/result_line.py /work/result.json /opt/grpo
# If the rollout engine (vLLM Neuron) was scheduled onto this pod, worker_extension.py's own
# recv_timing/checksum_timing lines land here, in /tmp/grpo-recv-timing.jsonl, as a Ray-forwarding-
# independent second copy of its [TAI-TIMING] logger.info() lines (see that file's own comment):
# plain kubectl logs of this container sees this cat directly, with no Ray actor-log forwarding
# involved. If rollout landed on the worker pod instead, this file is empty here.
[ -s /tmp/grpo-recv-timing.jsonl ] && { echo "[RECV_TIMING_DUMP head]"; cat /tmp/grpo-recv-timing.jsonl; }
echo "[HEAD] exit ${status}"
exit "$status"
