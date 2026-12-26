#!/usr/bin/env bash
# Runs inside the Job's pod. Checks out merlin at MERLIN_BASE and MERLIN_HEAD, times moe_ep_prefill with bench.py in
# ROUNDS rounds (base, then head, each a fresh process with its own compile cache), then writes the result with
# result.py and prints it with result_line.py. Reads MERLIN_REPO, MERLIN_BASE, MERLIN_HEAD_REPO, MERLIN_HEAD, ROUNDS,
# and passes CASES, WFMT and ITERS on to bench.py.
set -euo pipefail
S=$(dirname "$0")
: "${MERLIN_BASE:?}" "${MERLIN_HEAD:?}" "${MERLIN_REPO:?}"
W=/work
command -v git > /dev/null || { apt-get update -qq && apt-get install -y -qq git > /dev/null; }
git clone -q "$MERLIN_REPO" "$W/merlin"
git -C "$W/merlin" fetch -q "${MERLIN_HEAD_REPO:-$MERLIN_REPO}" "$MERLIN_HEAD"
head_sha=$(git -C "$W/merlin" rev-parse FETCH_HEAD)
base_sha=$(git -C "$W/merlin" rev-parse "$MERLIN_BASE")
git -C "$W/merlin" worktree add -q --detach "$W/base" "$base_sha"
git -C "$W/merlin" worktree add -q --detach "$W/head" "$head_sha"
mkdir -p "$W/res" "$W/outs"
export NEURON_RT_VISIBLE_CORES=0 NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 NEURON_RT_DISABLE_EXECUTION_BARRIER=1
for r in $(seq 1 "$ROUNDS"); do
  for side in base head; do
    PYTHONPATH=$W/$side NEURON_LIBTORCH_CACHE_ROOT=$W/cache-$side SIDE=$side OUT=$W/res/r$r-$side.json \
      OUTS_DIR=$W/outs python3 "$S/bench.py" 2>&1 | grep '^\[bench\]'
  done
done
python3 "$S/result.py" --work "$W" --rounds "$ROUNDS" --base "$base_sha" --head "$head_sha" --out "$W/result.json"
python3 "$S/result_line.py" "$W/result.json" "$S"
