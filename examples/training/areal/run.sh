#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes grpo-areal-result.json; see ../../common/run_example.py.
#   ./run.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
exec python3 ../../common/run_example.py --job-file kubernetes/grpo-areal-job.yaml --configmap grpo-areal-scripts \
  --file setup.sh --file rollout.sh --file trainer.sh --file gsm8k_rlvr.py --file areal_result.py --file constraints-rollout.txt --file constraints-trainer.txt \
  --file patches/areal-neuron.patch \
  --timeout 5700
