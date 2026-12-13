#!/usr/bin/env bash
# Rollout pod: Ray head and the node that hosts verl's vLLM Neuron server. It exits after the
# trainer pod has joined and left again.
set -euo pipefail
# vLLM Neuron rejects NEURON_RT_VISIBLE_CORES and always runs on the first core of the device
# named by NEURON_VISIBLE_DEVICES. The core the device plugin gave this pod is published as the
# Ray resource rollout_core_<n>, so that a trainer pod given core 0 can take core <n> instead.
plugin_core=${NEURON_RT_VISIBLE_CORES%%[-,]*}
bash /opt/grpo/setup.sh rollout
unset NEURON_RT_VISIBLE_CORES
export NEURON_VISIBLE_DEVICES=0 NEURON_RT_NUM_CORES=1 NEURON_SKIP_EFA_AFFINITY=1
ray start --head --port=6379 --num-gpus=0 --disable-usage-stats \
  --resources="{\"NEURON\": 1, \"rollout_node\": 1, \"rollout_core_${plugin_core}\": 1}" >/dev/null
echo "[ROLLOUT] Ray head up, NeuronCore 0 (device plugin gave core ${plugin_core})"
for i in $(seq 1 180); do
  ray status 2>/dev/null | grep -q trainer_node && break
  [ "$i" = 180 ] && { echo "[ROLLOUT] the trainer did not join within 45 minutes"; exit 1; }
  sleep 15
done
echo "[ROLLOUT] trainer joined"
while ray status 2>/dev/null | grep -q trainer_node; do sleep 15; done
ray stop --force >/dev/null 2>&1 || true
echo "[ROLLOUT] stopped after the trainer left"
