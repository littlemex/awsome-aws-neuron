#!/usr/bin/env bash
# Trainer container: AReaL's PPOTrainer (GRPO, FSDP) on the neuron device, using the rollout server.
set -uo pipefail
trap 'touch /work/trainer.done' EXIT
bash /opt/grpo/setup.sh trainer || exit 1
# The rollout runs on core 0 (see rollout.sh). If the plugin gave core 0 to this
# container, use the core it gave the rollout container instead.
rollout_alive() { [ ! -f /work/rollout.exited ] || { echo "[TRAINER] the rollout container exited"; exit 1; }; }
until [ -f /work/rollout.cores ]; do rollout_alive; sleep 5; done
rollout_core=$(cat /work/rollout.cores)
given_core=${NEURON_RT_VISIBLE_CORES}
if [ "${NEURON_RT_VISIBLE_CORES%%[-,]*}" = 0 ]; then
  export NEURON_RT_VISIBLE_CORES=${rollout_core}
elif [ "${rollout_core%%[-,]*}" != 0 ]; then
  echo "[TRAINER] warning: the rollout runs on core 0, outside this pod's cores (${NEURON_RT_VISIBLE_CORES}, ${rollout_core}); it fails if another workload uses core 0"
fi
echo "[TRAINER] NeuronCore ${NEURON_RT_VISIBLE_CORES}, rollout on core 0"
printf '{"given_to_trainer": "%s", "given_to_rollout": "%s", "trainer_runs_on": "%s", "rollout_runs_on": "0"}\n' \
  "$given_core" "$rollout_core" "$NEURON_RT_VISIBLE_CORES" > /work/cores.json
until [ -f /work/model.ready ] && curl -sf localhost:8000/health >/dev/null; do rollout_alive; sleep 15; done
echo "[TRAINER] rollout server is up"
cd /opt/AReaL
AREAL_SPMD_MODE=1 AREAL_LLM_SERVER_ADDRS=localhost:8000 torchrun --nnodes 1 --nproc-per-node 1 \
  --master-addr localhost --master-port 29500 /opt/grpo/gsm8k_rlvr.py --config examples/math/gsm8k_grpo_cpu.yaml \
  actor.path=/work/model +total_train_steps=2 total_train_epochs=1 \
  cluster.n_gpus_per_node=1 cluster.fileroot=/work/areal cluster.name_resolve.nfs_record_root=/work/name-resolve \
  actor.weight_update_mode=disk actor.gradient_checkpointing=false \
  train_dataset.batch_size=2 gconfig.n_samples=4 gconfig.max_new_tokens=256 gconfig.max_tokens=512 \
  actor.reward_norm.group_size=4 rollout.max_concurrent_rollouts=4 \
  saver.freq_epochs=null evaluator.freq_epochs=null recover.freq_epochs=null 2>&1 | tee /work/train.log
status=${PIPESTATUS[0]}
python3 /opt/grpo/areal_result.py /work/train.log /work/rollout.log 2 /work/result.json
python3 /opt/grpo/result_line.py /work/result.json /opt/grpo
echo "[TRAINER] exit ${status}"
exit "$status"
