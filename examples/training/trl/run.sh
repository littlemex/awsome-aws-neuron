#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes grpo-trl-result.json; see ../../common/run_example.py.
#   ./run.sh                      KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
#   RL_PUSHGATEWAY_URL=<url> ./run.sh   also pushes the step metrics for the RL dashboard
#   TRAIN_STEPS=200 LEARNING_RATE=3e-6 REWARD=gsm8k EVAL_N=100 TRAIN_ROWS=7473 ./run.sh   a learning run, not the smoke test
set -euo pipefail
cd "$(dirname "$0")"
exec python3 ../../common/run_example.py --job-file kubernetes/grpo-trl-job.yaml --configmap grpo-trl-scripts \
  --file grpo_trl.py --file prepare_gsm8k.py --file requirements.txt \
  --pass-env RL_PUSHGATEWAY_URL --pass-env TRAIN_STEPS --pass-env LEARNING_RATE --pass-env MAX_COMPLETION_LEN \
  --pass-env REWARD --pass-env EVAL_N --pass-env EVAL_MAX_NEW --pass-env TRAIN_ROWS --timeout 10800
