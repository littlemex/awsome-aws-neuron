#!/usr/bin/env bash
# Times merlin's Cosmos3-Nano transformer call at two merlin commits on the current kubectl context and writes
# merlin-cosmos3-nano-gen-call-result.json; see ../../examples/common/run_example.py.
#   MERLIN_BASE=<commit> MERLIN_HEAD=<branch or commit> ./run.sh
#   MERLIN_HEAD_REPO (default: merlin's GitHub repository), BASE_FLAGS and HEAD_FLAGS (NAME=VALUE,...: environment
#   switches of each side), CALLS, ROUNDS, REPS, DECODE=1 (also time the video's VAE decode), DECODE_ROUNDS,
#   KUBE_CONTEXT, NAMESPACE, NODE_SELECTOR, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
: "${MERLIN_BASE:?set MERLIN_BASE to the merlin commit to compare against}"
: "${MERLIN_HEAD:?set MERLIN_HEAD to the merlin branch or commit to measure}"
exec python3 ../../examples/common/run_example.py --job-file kubernetes/merlin-cosmos3-nano-gen-call-job.yaml \
  --configmap merlin-cosmos3-nano-gen-call-scripts --file ab.sh --file bench.py --file gold.py --file result.py \
  --file requirements.txt --file decode_ref.py --file decode_bench.py --pass-env MERLIN_BASE --pass-env MERLIN_HEAD_REPO --pass-env MERLIN_HEAD \
  --pass-env BASE_FLAGS --pass-env HEAD_FLAGS --pass-env CALLS --pass-env ROUNDS --pass-env REPS --pass-env DECODE --pass-env DECODE_ROUNDS --timeout 14400
