#!/usr/bin/env bash
# Trainer pod: joins the rollout pod's Ray cluster, then runs verl's separate-async GRPO with an
# FSDP2 actor on the neuron device.
set -uo pipefail
bash /opt/grpo/setup.sh trainer || exit 1
# Reads ray status once and then searches it: with pipefail, "ray status | grep -q" can fail when grep exits first.
ray_has() { local out; out=$(ray status "${@:2}" 2>/dev/null) || return 1; grep -q "$1" <<<"$out"; }
for i in $(seq 1 120); do
  ray_has rollout_node --address="${RAY_HEAD}:6379" && break
  [ "$i" = 120 ] && { echo "[TRAINER] the rollout pod did not start a Ray head within 30 minutes"; exit 1; }
  sleep 15
done
status_out=$(ray status --address="${RAY_HEAD}:6379")
rollout_core=$(grep -oE 'rollout_core_[0-9]+' <<<"$status_out" | head -1)
rollout_core=${rollout_core#rollout_core_}
[[ $rollout_core =~ ^[0-9]+$ ]] || { echo "[TRAINER] the rollout pod did not publish its NeuronCore"; exit 1; }
# The rollout always runs on core 0 (see rollout.sh). If the device plugin gave this pod core 0,
# take the core it gave the rollout pod instead.
given_core=${NEURON_RT_VISIBLE_CORES}
if [ "${NEURON_RT_VISIBLE_CORES%%[-,]*}" = 0 ]; then
  export NEURON_RT_VISIBLE_CORES=${rollout_core}
elif [ "${rollout_core}" != 0 ]; then
  echo "[TRAINER] warning: the rollout runs on core 0, outside both pods' cores; it fails if another workload uses core 0"
fi
ray start --address="${RAY_HEAD}:6379" --num-gpus=0 --resources='{"NEURON": 1, "trainer_node": 1}' --disable-usage-stats >/dev/null || exit 1
echo "[TRAINER] NeuronCore ${NEURON_RT_VISIBLE_CORES}, rollout on core 0"
printf '{"given_to_trainer": "%s", "given_to_rollout": "%s", "trainer_runs_on": "%s", "rollout_runs_on": "0"}\n' \
  "$given_core" "$rollout_core" "$NEURON_RT_VISIBLE_CORES" > /work/cores.json
cd /opt/verl
# Pin the trainer pool to this pod and the rollout pool to the rollout pod.
export VERL_PLATFORM=aws
export VERL_POOL_NODE_RESOURCES='{"global_pool": "trainer_node", "rollout_pool_": "rollout_node"}'
python3 /opt/grpo/launch.py \
  trainer.v1.trainer_mode=separate_async trainer.v1.separate_async.watermark_batches=1 trainer.v1.separate_async.parameter_sync_step=2 \
  trainer.v1.sampler.max_off_policy_threshold=8 trainer.v1.sampler.max_off_policy_strategy=drop transfer_queue.enable=True \
  data.train_files=/work/data/gsm8k/train.parquet data.val_files=/work/data/gsm8k/test.parquet data.prompt_key=prompt \
  data.truncation=left data.filter_overlong_prompts=True data.return_raw_chat=True +data.apply_chat_template_kwargs.enable_thinking=False data.max_prompt_length=512 data.max_response_length=256 \
  data.train_batch_size=2 data.gen_batch_size=1 data.dataloader_num_workers=0 \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
  actor_rollout_ref.model.path=/work/model actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=False \
  actor_rollout_ref.model.use_fused_kernels=False +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.use_torch_compile=False actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=1 actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=False actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.nnodes=1 actor_rollout_ref.rollout.n_gpus_per_node=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.calculate_log_probs=False actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.enforce_eager=False actor_rollout_ref.rollout.free_cache_engine=False +actor_rollout_ref.rollout.enable_sleep_mode=False \
  actor_rollout_ref.rollout.enable_prefix_caching=False actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.rollout.max_num_seqs=8 actor_rollout_ref.rollout.max_num_batched_tokens=1024 actor_rollout_ref.rollout.max_model_len=1024 \
  actor_rollout_ref.rollout.load_format=auto \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=verl.workers.rollout.vllm.utils.neuron_worker_extension.NeuronWorkerExtension \
  actor_rollout_ref.rollout.checkpoint_engine.backend=ray_host \
  reward.reward_manager.name=dapo reward.custom_reward_function.path=/opt/grpo/gsm8k_reward.py reward.custom_reward_function.name=compute_score trainer.logger='["console"]' trainer.project_name=neuron trainer.experiment_name=verl-neuron \
  trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 trainer.resume_mode=disable \
  trainer.nnodes=1 trainer.n_gpus_per_node=1 trainer.total_epochs=1 trainer.total_training_steps=2 \
  +ray_kwargs.ray_init.address=auto \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_PLATFORM=aws \
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_POOL_NODE_RESOURCES='$VERL_POOL_NODE_RESOURCES'" 2>&1 | tee /work/train.log
status=${PIPESTATUS[0]}
ray stop --force >/dev/null 2>&1
python3 /opt/grpo/verl_result.py /work/train.log 2 /work/result.json
python3 /opt/grpo/result_line.py /work/result.json /opt/grpo
echo "[TRAINER] exit ${status}"
exit "$status"
