#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes grpo-skyrl-result.json; see ../../common/run_example.py.
#   ./run.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
exec python3 ../../common/run_example.py --job-file kubernetes/grpo-skyrl-job.yaml --configmap grpo-skyrl-scripts \
  --file setup.sh --file rollout.sh --file trainer.sh --file prepare_gsm8k.py --file skyrl_result.py --file constraints-rollout.txt --file constraints-trainer.txt \
  --file patches/skyrl-neuron.patch \
  --timeout 5700
