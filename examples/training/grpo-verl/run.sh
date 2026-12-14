#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes grpo-verl-trainer-result.json; see ../../common/run_example.py.
#   ./run.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
exec python3 ../../common/run_example.py --job-file kubernetes/grpo-verl.yaml --job grpo-verl-trainer --configmap grpo-verl-scripts \
  --file setup.sh --file rollout.sh --file trainer.sh --file launch.py --file gsm8k_reward.py --file verl_result.py --file constraints-rollout.txt --file constraints-trainer.txt \
  --file patches/verl-neuron.patch \
  --timeout 5700
