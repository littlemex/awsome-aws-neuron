#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes grpo-pytorch-result.json; see ../../common/run_example.py.
#   ./run.sh                      KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
#   RL_PUSHGATEWAY_URL=<url> ./run.sh   also pushes the step metrics for the RL dashboard
set -euo pipefail
cd "$(dirname "$0")"
exec python3 ../../common/run_example.py --job-file kubernetes/grpo-pytorch-job.yaml --configmap grpo-pytorch-scripts \
  --file grpo_pytorch.py --file prepare_gsm8k.py --file requirements.txt --pass-env RL_PUSHGATEWAY_URL --timeout 3600
