#!/usr/bin/env bash
# Runs the parameter sweeps of sweeps.py on one logical NeuronCore of a trn2 instance, in the same pinned image as
# run.sh, and writes one JSON line per point to $RESULT_DIR/sweeps.jsonl.
#   ./sweeps.sh [group...]   RESULT_DIR (default ~/awsome-aws-neuron-results/nki-workshop-sweeps), CORE (default 0)
set -euo pipefail
cd "$(dirname "$0")"
HERE=$(pwd)
IMAGE=public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b
NRTPY=nrtpy==2.36.47+16ab5d80
NEURON_PIP=https://pip.repos.neuron.amazonaws.com
RESULT_DIR=${RESULT_DIR:-$HOME/awsome-aws-neuron-results/nki-workshop-sweeps}
CORE=${CORE:-0}
mkdir -p "$RESULT_DIR/work"
devices=()
for d in /dev/neuron*; do devices+=(--device="$d"); done
in_image() {
  docker run --rm "${devices[@]}" -v "$HERE:/w:ro" -v "$RESULT_DIR:/r" \
    -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib "$@"
}
names=()
for g in "$@"; do
  while read -r n; do names+=("$n"); done < <(in_image --entrypoint python3 "$IMAGE" /w/sweeps.py cases "$g")
done
echo "[INFO] sweeping ${*:-every group} on logical core $CORE"
in_image -e NEURON_RT_VISIBLE_CORES="$CORE" --entrypoint bash "$IMAGE" -c \
  "pip install -q --no-deps --extra-index-url $NEURON_PIP $NRTPY && cd /r/work && python3 /w/sweeps.py run /r/work ${names[*]:-}" \
  2> "$RESULT_DIR/sweeps.log" | grep '^{' > "$RESULT_DIR/sweeps.jsonl"
echo "[INFO] $(grep -c '"correct": true' "$RESULT_DIR/sweeps.jsonl") of $(wc -l < "$RESULT_DIR/sweeps.jsonl") points match NumPy -> $RESULT_DIR/sweeps.jsonl"
