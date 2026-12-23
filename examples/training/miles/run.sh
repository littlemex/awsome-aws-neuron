#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes grpo-miles-result.json; see ../../common/run_example.py.
#   MILES_NEURON_IMAGE=<image built as the README describes> ./run.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
#   RECIPE=learn NUM_ROLLOUT=20 LR=3e-6 EVAL_N=100 ./run.sh   a learning run instead of the smoke test (Issue #37)
set -euo pipefail
cd "$(dirname "$0")"
exec python3 ../../common/run_example.py --job-file kubernetes/grpo-miles-job.yaml --configmap grpo-miles-launch \
  --file run_qwen3_0p6b_trn2.py --file prepare_gsm8k.py --file miles_result.py --file digits_reward.py \
  --file gsm8k_eval.py \
  --placeholder MILES_NEURON_IMAGE --pass-env RECIPE --pass-env NUM_ROLLOUT --pass-env LR --pass-env EVAL_N \
  --pass-env EVAL_MAX_NEW --timeout 10800
