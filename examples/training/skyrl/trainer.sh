#!/usr/bin/env bash
# Trainer container: SkyRL's GRPO trainer (FSDP) on the neuron device, using the rollout server.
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
python3 /opt/grpo/prepare_gsm8k.py || exit 1
until [ -f /work/model.ready ] && curl -sf localhost:8001/health >/dev/null; do rollout_alive; sleep 15; done
echo "[TRAINER] rollout server is up"
cd /opt/SkyRL
ray start --head --num-gpus=1 --disable-usage-stats >/dev/null
export RAY_ADDRESS=auto
python3 -m skyrl.train.entrypoints.main_base \
  data.train_data="['/work/data/train.parquet']" data.val_data="['/work/data/validation.parquet']" \
  trainer.algorithm.advantage_estimator=grpo trainer.policy.model.path=/work/model \
  trainer.placement.colocate_all=false trainer.strategy=fsdp \
  trainer.placement.policy_num_gpus_per_node=1 trainer.placement.ref_num_gpus_per_node=1 \
  trainer.algorithm.use_kl_loss=false trainer.flash_attn=false trainer.remove_microbatch_padding=false \
  trainer.epochs=1 trainer.train_batch_size=2 trainer.policy_mini_batch_size=2 \
  trainer.micro_forward_batch_size_per_gpu=1 trainer.micro_train_batch_size_per_gpu=1 \
  trainer.eval_before_train=false trainer.eval_interval=-1 trainer.ckpt_interval=100 \
  trainer.max_prompt_length=512 generator.sampling_params.max_generate_length=256 \
  generator.n_samples_per_prompt=4 environment.env_class=gsm8k generator.sampling_params.logprobs=null \
  generator.chat_template_kwargs.enable_thinking=false \
  generator.inference_engine.run_engines_locally=false \
  generator.inference_engine.external_proxy_url=http://127.0.0.1:8001 \
  "generator.inference_engine.external_server_urls=['http://127.0.0.1:8001']" \
  generator.inference_engine.enable_prefix_caching=false \
  generator.inference_engine.weight_sync_backend=delta \
  generator.inference_engine.delta_weight_sync.sync_dir=/work/delta \
  generator.inference_engine.delta_weight_sync.local_checkpoint_dir=/work/delta-ckpt \
  trainer.logger=console trainer.project_name=neuron trainer.run_name=gsm8k-neuron \
  trainer.resume_mode=null trainer.log_path=/work/skyrl-logs trainer.ckpt_path=/work/ckpt 2>&1 | tee /work/train.log
status=${PIPESTATUS[0]}
ray stop --force >/dev/null 2>&1
python3 /opt/grpo/skyrl_result.py /work/train.log /work/rollout.log 2 /work/result.json
python3 /opt/grpo/result_line.py /work/result.json /opt/grpo
echo "[TRAINER] exit ${status}"
exit "$status"
