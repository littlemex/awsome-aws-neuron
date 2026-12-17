#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes grpo-miles-result.json; see ../../common/run_example.py.
#   MILES_NEURON_IMAGE=<image built as the README describes> ./run.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
exec python3 ../../common/run_example.py --job-file kubernetes/grpo-miles-job.yaml --configmap grpo-miles-launch \
  --file run_qwen3_0p6b_trn2.py --file prepare_gsm8k.py --file miles_result.py --file digits_reward.py \
  --placeholder MILES_NEURON_IMAGE --pass-env NUM_ROLLOUT --pass-env ROLLOUT_BATCH --pass-env N_SAMPLES --pass-env MAX_RESPONSE_LEN --pass-env GLOBAL_BATCH --pass-env ENABLE_EVAL --pass-env MILES_REWARD --pass-env MILES_EVAL_N --pass-env MILES_LR --timeout "${RUN_TIMEOUT:-5400}"
