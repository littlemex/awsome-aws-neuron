#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes strided-device-copy-result.json; see ../../common/run_example.py.
#   ./run.sh                      KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
exec python3 ../../common/run_example.py --job-file kubernetes/strided-device-copy-job.yaml --configmap strided-device-copy-scripts \
  --file devcopy_test.py --timeout 1800
