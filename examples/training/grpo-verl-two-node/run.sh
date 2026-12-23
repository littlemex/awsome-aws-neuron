#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes grpo-verl-two-node-head-result.json;
# see ../../common/run_example.py.
#   ./run.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
#   MODEL_HF_REPO, MODEL_REVISION and GRPO_BUCKET_MB are optional too, to run the same two-node
#   setup with a different model (setup.sh's own Qwen3-0.6B pin otherwise) or weight-sync bucket
#   size (actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes, 64 otherwise)
set -euo pipefail
cd "$(dirname "$0")"

# A fresh SSH keypair for this run only: it authorizes the head pod to reach the worker pod's sshd
# for the lifetime of this Job, and nothing else (see kubernetes/grpo-verl-two-node.yaml and
# micro-benchmarks/nccom-test-efa/run.sh, the same pattern). The Secret that carries it is deleted
# with every other object of the manifest when run_example.py starts and ends (see README.md).
key_dir=$(mktemp -d)
trap 'rm -rf "$key_dir"' EXIT
ssh-keygen -q -t ed25519 -N "" -C grpo-verl-two-node -f "$key_dir/id_ed25519"
export GRPO_TWO_NODE_SSH_PRIVATE_KEY_B64 GRPO_TWO_NODE_SSH_PUBLIC_KEY_B64
GRPO_TWO_NODE_SSH_PRIVATE_KEY_B64=$(base64 <"$key_dir/id_ed25519" | tr -d '\n')
GRPO_TWO_NODE_SSH_PUBLIC_KEY_B64=$(base64 <"$key_dir/id_ed25519.pub" | tr -d '\n')

exec python3 ../../common/run_example.py \
  --job-file kubernetes/grpo-verl-two-node.yaml --job grpo-verl-two-node-head --configmap grpo-verl-two-node-scripts \
  --file grpo-head.sh --file grpo-worker.sh --file setup.sh --file neuron_gsm8k.yaml \
  --file grpo_two_node_result.py --file efa_iface.sh --file hw_counters.sh \
  --file patches/verl-hardware-plugin-sampler.patch \
  --placeholder GRPO_TWO_NODE_SSH_PRIVATE_KEY_B64 --placeholder GRPO_TWO_NODE_SSH_PUBLIC_KEY_B64 \
  --pass-env MODEL_HF_REPO --pass-env MODEL_REVISION --pass-env GRPO_BUCKET_MB \
  --timeout 7500
