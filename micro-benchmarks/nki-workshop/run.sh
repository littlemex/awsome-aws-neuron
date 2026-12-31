#!/usr/bin/env bash
# Runs every case of workshop.py on a trn2 instance: builds each kernel in the pinned image, checks it against NumPy
# on one logical NeuronCore, times it with the device clock, runs the multi-core probe, and then the collectives
# sweep of collectives.sh. Run it on the trn2 instance itself while no other job uses its NeuronCores.
#   ./run.sh      RESULT_DIR (default ~/awsome-aws-neuron-results/nki-workshop), CORE (default 0),
#                 SKIP_COLLECTIVES=1 and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
HERE=$(pwd)
IMAGE=public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b
NRTPY=nrtpy==2.36.47+16ab5d80
NEURON_PIP=https://pip.repos.neuron.amazonaws.com
NEURON_BIN=/opt/aws/neuron/bin
RESULT_DIR=${RESULT_DIR:-$HOME/awsome-aws-neuron-results/nki-workshop}
CORE=${CORE:-0}

for c in docker git python3 "$NEURON_BIN/neuron-ls"; do
  command -v "$c" > /dev/null || { echo "[ERROR] $c not found; see Prerequisites in README.md" >&2; exit 1; }
done
if [ -n "$(git status --porcelain -- .)" ] && [ "${ALLOW_DIRTY:-}" != 1 ]; then
  echo "[ERROR] uncommitted changes in $HERE; commit them or set ALLOW_DIRTY=1" >&2; exit 1
fi
mkdir -p "$RESULT_DIR"
rm -rf "$RESULT_DIR/work" "$RESULT_DIR"/cases.jsonl "$RESULT_DIR"/cores.jsonl
mkdir -p "$RESULT_DIR/work"
docker pull -q "$IMAGE" > /dev/null

devices=()
for d in /dev/neuron*; do devices+=(--device="$d"); done
# nrtpy is the Neuron runtime's Python binding; the image does not ship it, so every container installs the pinned
# wheel from the Neuron pip repository before it runs workshop.py.
in_image() {
  docker run --rm "${devices[@]}" -v "$HERE:/w:ro" -v "$RESULT_DIR:/r" \
    -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib "$@"
}
setup="pip install -q --no-deps --extra-index-url $NEURON_PIP $NRTPY"

echo "[INFO] building and checking $(in_image --entrypoint python3 "$IMAGE" /w/workshop.py cases | wc -l) cases on logical core $CORE"
in_image -e NEURON_RT_VISIBLE_CORES="$CORE" --entrypoint bash "$IMAGE" -c \
  "$setup && cd /r/work && python3 /w/workshop.py run /r/work" 2> "$RESULT_DIR/cases.log" | grep '^{' > "$RESULT_DIR/cases.jsonl"

echo "[INFO] multi-core probe"
probe=""
for c in stream_1g_grid1 stream_1g_griddefault matmul_rate_bf16_long_grid1 matmul_rate_bf16_long_griddefault; do
  probe="$probe python3 /w/workshop.py cores /r/work $c 100 0 0,1 0-3 0-63:4 0-63 &&"
done
in_image --entrypoint bash "$IMAGE" -c "$setup && $probe true" 2> "$RESULT_DIR/cores.log" \
  | grep '^{' > "$RESULT_DIR/cores.jsonl"

[ "${SKIP_COLLECTIVES:-}" = 1 ] || RESULT_DIR=$RESULT_DIR/collectives ./collectives.sh

python3 summarize.py "$RESULT_DIR"
