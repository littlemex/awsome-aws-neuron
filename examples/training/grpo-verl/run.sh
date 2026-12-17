#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes grpo-verl-result.json; see ../../common/run_example.py.
#   ./run.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
exec python3 ../../common/run_example.py --job-file kubernetes/grpo-verl.yaml --job grpo-verl --configmap grpo-verl-scripts \
  --file grpo.sh --file setup.sh --file neuron_gsm8k.yaml --file verl_result.py --file plugin-sampler.patch \
  --pass-env TRAIN_STEPS --pass-env VERL_OVERRIDES --pass-env SKIP_EFA_AFFINITY --pass-env VERL_MODEL --pass-env MODEL_REVISION --timeout "${RUN_TIMEOUT:-7500}"
