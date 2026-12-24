#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes fsdp2-precision-result.json; see ../../common/run_example.py.
#   ./run.sh                      KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
exec python3 ../../common/run_example.py --job-file kubernetes/fsdp2-precision-job.yaml --configmap fsdp2-precision-scripts \
  --file fsdp2_precision.py --file nki_fp8_matmul_check.py --file scale_config_probe.py --file merge_results.py --timeout 3600
