#!/usr/bin/env bash
# Times merlin's Ergo prefill MoE kernel at two merlin commits on the current kubectl context and writes
# merlin-ergo-moe-prefill-result.json; see ../../examples/common/run_example.py.
#   MERLIN_BASE=<commit> MERLIN_HEAD=<branch or commit> ./run.sh
#   MERLIN_HEAD_REPO (default: merlin's GitHub repository), CASES, WFMT, KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1
#   and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
: "${MERLIN_BASE:?set MERLIN_BASE to the merlin commit to compare against}"
: "${MERLIN_HEAD:?set MERLIN_HEAD to the merlin branch or commit to measure}"
export MERLIN_HEAD_REPO=${MERLIN_HEAD_REPO:-https://github.com/uw-syfi/merlin.git}
exec python3 ../../examples/common/run_example.py --job-file kubernetes/merlin-ergo-moe-prefill-job.yaml \
  --configmap merlin-ergo-moe-prefill-scripts --file ab.sh --file bench.py --file result.py \
  --pass-env MERLIN_BASE --pass-env MERLIN_HEAD_REPO --pass-env MERLIN_HEAD \
  --pass-env CASES --pass-env WFMT --timeout 3600
