#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes grpo-verl-disaggregated-head-result.json;
# see ../../../common/run_example.py.
#   ./run.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
#   MODEL_HF_REPO, MODEL_REVISION and GRPO_BUCKET_MB are optional too, to run the same two-node
#   setup with a different model (setup.sh's own Qwen3-0.6B pin otherwise) or weight-sync bucket
#   size (actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes, 64 otherwise)
set -euo pipefail
cd "$(dirname "$0")"

# A fresh SSH keypair for this run only: it authorizes the head pod to reach the worker pod's sshd
# for the lifetime of this Job, and nothing else (see kubernetes/grpo-verl-disaggregated.yaml and
# micro-benchmarks/nccom-test-efa/run.sh, the same pattern). The Secret that carries it is deleted
# with every other object of the manifest when run_example.py starts and ends (see README.md).
key_dir=$(mktemp -d)
trap 'rm -rf "$key_dir"' EXIT
ssh-keygen -q -t ed25519 -N "" -C grpo-verl-disaggregated -f "$key_dir/id_ed25519"
export GRPO_TWO_NODE_SSH_PRIVATE_KEY_B64 GRPO_TWO_NODE_SSH_PUBLIC_KEY_B64
GRPO_TWO_NODE_SSH_PRIVATE_KEY_B64=$(base64 <"$key_dir/id_ed25519" | tr -d '\n')
GRPO_TWO_NODE_SSH_PUBLIC_KEY_B64=$(base64 <"$key_dir/id_ed25519.pub" | tr -d '\n')

# MODEL_HF_REPO/MODEL_REVISION/GRPO_BUCKET_MB default to setup.sh's own Qwen3-0.6B pin and
# neuron_gsm8k.yaml's own 64; the manifest's placeholder tokens are not these variables' own
# names (the manifest also has a "- name: MODEL_REVISION" field, and a placeholder is a literal
# text substitution over the whole manifest, so reusing the variable's name as its own placeholder
# would rewrite that unrelated field too).
: "${MODEL_HF_REPO:=Qwen/Qwen3-0.6B}"
: "${MODEL_REVISION:=c1899de289a04d12100db370d81485cdf75e47ca}"
: "${GRPO_BUCKET_MB:=64}"
# "timing" applies only the [TAI-TIMING] logging patch (setup.sh's own default, and every earlier
# result in results/verl-scale/); "timing-fixed" adds the one fix it measured a need for
# (worker_extension.py reusing one host buffer instead of allocating a new one per weight-sync
# bucket); "timing-fixed2" adds a second fix on top (weight_layout.py's apply_box copies
# device-to-device for the common row-sharded case, skipping the host round trip altogether, and
# only stages the few genuinely strided pieces through host). Each name selects the one patch file
# of that name in patches/, to compare the per-phase timing before and after each fix.
: "${GRPO_TIMING_VARIANT:=timing}"
# GRPO_ROLLOUT_OVERRIDES (optional): space-separated extra Hydra overrides for a one-setting-at-a-
# time rollout/vLLM config sweep; a single space (not the empty string: run_example.py's
# --placeholder requires the environment variable it substitutes to be set to a truthy value, and
# bash's "read -a" below still parses a lone space into zero words) by default, i.e.
# neuron_gsm8k.yaml's own values with nothing added.
: "${GRPO_ROLLOUT_OVERRIDES:= }"
# GRPO_NEURON_DEVICES (optional): how many whole Neuron devices (and the same number of EFA
# interfaces) each pod requests, 1 by default (today's TP<=2 setup, one Neuron device and its one
# EFA, unchanged). Each requested device contributes two logical NeuronCores (see grpo-head.sh's
# own "ray start" comment), so GRPO_NEURON_DEVICES=4 is TP=8. The cluster's k8s-neuron-scheduler
# only accepts certain device counts for trn2.48xlarge (1 and 4 confirmed on this cluster; 2 and
# 16 were rejected outright with "does not support requests for device: N", not a scheduling
# conflict -- checked directly, not assumed). GRPO_NEURON_DEVICES=1 keeps using the default
# scheduler (nothing new to deploy); any other value requests more than one device per pod, which
# needs a scheduler extender named "my-scheduler" paired with k8s-neuron-scheduler already
# deployed into kube-system (see README.md's Prerequisites section).
: "${GRPO_NEURON_DEVICES:=1}"
if [ "$GRPO_NEURON_DEVICES" -eq 1 ]; then
  GRPO_SCHEDULER_NAME=default-scheduler
else
  GRPO_SCHEDULER_NAME=my-scheduler
fi
export GRPO_MODEL_HF_REPO_VALUE=$MODEL_HF_REPO GRPO_MODEL_REVISION_VALUE=$MODEL_REVISION \
  GRPO_BUCKET_MB_VALUE=$GRPO_BUCKET_MB GRPO_TIMING_VARIANT_VALUE=$GRPO_TIMING_VARIANT \
  GRPO_ROLLOUT_OVERRIDES_VALUE=$GRPO_ROLLOUT_OVERRIDES GRPO_NEURON_DEVICES_VALUE=$GRPO_NEURON_DEVICES \
  GRPO_SCHEDULER_NAME_VALUE=$GRPO_SCHEDULER_NAME

exec python3 ../../../common/run_example.py \
  --job-file kubernetes/grpo-verl-disaggregated.yaml --job grpo-verl-disaggregated-head --configmap grpo-verl-disaggregated-scripts \
  --file grpo-head.sh --file grpo-worker.sh --file setup.sh --file neuron_gsm8k.yaml \
  --file grpo_two_node_result.py --file efa_iface.sh --file hw_counters.sh \
  --file patches/verl-hardware-plugin-sampler.patch --file patches/verl-hardware-plugin-timing.patch \
  --file patches/verl-hardware-plugin-timing-fixed.patch --file patches/verl-hardware-plugin-timing-fixed2.patch \
  --file patches/verl-hardware-plugin-timing-fixed2-efa.patch \
  --placeholder GRPO_TWO_NODE_SSH_PRIVATE_KEY_B64 --placeholder GRPO_TWO_NODE_SSH_PUBLIC_KEY_B64 \
  --placeholder GRPO_MODEL_HF_REPO_VALUE --placeholder GRPO_MODEL_REVISION_VALUE --placeholder GRPO_BUCKET_MB_VALUE \
  --placeholder GRPO_TIMING_VARIANT_VALUE --placeholder GRPO_ROLLOUT_OVERRIDES_VALUE \
  --placeholder GRPO_NEURON_DEVICES_VALUE --placeholder GRPO_SCHEDULER_NAME_VALUE \
  --timeout 7500
