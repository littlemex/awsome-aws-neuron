#!/usr/bin/env bash
# Runs VibeSys on a trn2.3xlarge of the current kubectl context, re-measures its result in a separate container and
# writes vibesys-trn2-result.json (and vibesys-trn2.bundle, the run's commits); see ../../common/run_example.py.
#
#   kubectl create secret generic vibesys-model --from-literal=ANTHROPIC_BASE_URL=https://... \
#     --from-literal=ANTHROPIC_AUTH_TOKEN=...
#   IMAGE=<registry>/vibesys-trn2@sha256:... ./run.sh
#
# Environment:
#   IMAGE      required: the image ./build.sh pushed, by digest
#   BUDGET     optimizer time budget (default 90m)     HARD_LIMIT  the agent is stopped after this (default 170m)
#   TASK       default dense-qwen3-0.6b-trn2           FANOUT      default 3
#   MODEL      default: the image's CLAUDE_MODEL       MAX_USD     model spend the CLI stops at (default 200)
#   VERIFY_RUNS  alternating benchmark runs (default 5)
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, NODE_SELECTOR, KEEP=1, ALLOW_DIRTY=1: see run_example.py
#
# A run costs real model calls: the one in results/2026-12-29 took 74 minutes and about 71 USD at list price.
set -euo pipefail
cd "$(dirname "$0")"
: "${IMAGE:?set IMAGE to the image ./build.sh pushed, by digest}"
export IMAGE
RESULT_DIR=${RESULT_DIR:-$HOME/awsome-aws-neuron-results}
export RESULT_DIR
status=0
python3 ../../common/run_example.py --job-file kubernetes/vibesys-job.yaml --configmap vibesys-trn2-scripts \
  --file run-vibesys.sh --file result.py --file verify.py --placeholder IMAGE \
  --pass-env BUDGET --pass-env HARD_LIMIT --pass-env TASK --pass-env FANOUT --pass-env MODEL --pass-env MAX_USD \
  --pass-env VERIFY_RUNS --timeout 16200 || status=$?
# The verifier printed the run's commits into its log.
log=$(ls -t "$RESULT_DIR"/vibesys-trn2-*.log 2>/dev/null | head -1 || true)
if [ -n "$log" ] && grep -q '^-----BEGIN RESULT BUNDLE-----' "$log"; then
  sed -n '/^-----BEGIN RESULT BUNDLE-----/,/^-----END RESULT BUNDLE-----/p' "$log" | sed '1d;$d' | base64 -d \
    > "$RESULT_DIR/vibesys-trn2.bundle"
  echo "[RUN] the run's commits: $RESULT_DIR/vibesys-trn2.bundle (git clone it)"
fi
exit "$status"
