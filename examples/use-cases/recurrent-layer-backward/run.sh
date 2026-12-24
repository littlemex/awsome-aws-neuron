#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes recurrent-layer-backward-result.json; see ../../common/run_example.py.
#   ./run.sh                      KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
exec python3 ../../common/run_example.py --job-file kubernetes/recurrent-layer-backward-job.yaml --configmap recurrent-layer-backward-scripts \
  --file mamba2_ssd_bwd.py --file gdn_bwd.py --file merge_results.py --timeout 3600
