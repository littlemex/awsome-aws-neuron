#!/usr/bin/env bash
# Rollout container: AReaL's vLLM server on vLLM Neuron, stopped when the trainer finishes.
set -euo pipefail
# Tell the trainer container when this side stops, so that it does not wait for a server that is gone.
trap 'touch /work/rollout.exited' EXIT
# Record the core the device plugin gave this container before anything else (see below).
echo "${NEURON_RT_VISIBLE_CORES}" > /work/rollout.cores
bash /opt/grpo/setup.sh rollout
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', revision='${MODEL_REVISION}', local_dir='/work/model')"
touch /work/model.ready

# vLLM Neuron rejects NEURON_RT_VISIBLE_CORES and always runs on the first core of
# the device named by NEURON_VISIBLE_DEVICES. trainer.sh takes the core recorded in
# /work/rollout.cores if the plugin gave the trainer core 0.
unset NEURON_RT_VISIBLE_CORES
export NEURON_VISIBLE_DEVICES=0 NEURON_RT_NUM_CORES=1 NEURON_SKIP_EFA_AFFINITY=1
# vLLM Neuron does not implement reset_encoder_cache, which pause(clear_cache=True) calls.
export AREAL_VLLM_PAUSE_CLEAR_CACHE=0
cd /opt/AReaL
python3 -m areal.engine.vllm_ext.areal_vllm_server --model /work/model \
  --worker-extension-cls areal.engine.vllm_ext.vllm_worker_extension.VLLMWorkerExtension \
  --max-model-len 512 --max-num-seqs 4 --tensor-parallel-size 1 --port 8000 --no-enable-prefix-caching > >(tee /work/rollout.log) 2>&1 &
server=$!
until [ -f /work/trainer.done ]; do
  kill -0 "$server" 2>/dev/null || { echo "[ROLLOUT] server exited"; exit 1; }
  sleep 10
done
kill "$server"
echo "[ROLLOUT] stopped after the trainer finished"
