#!/usr/bin/env bash
# Runs inside the Job's pod: installs merlin (unless the image has it), downloads the checkpoint, generates one image
# with merlin's own command and prints the result with result_line.py.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
export PREFIX=${PREFIX:-/work/cosmos3}
if [ "$(cat /opt/cosmos3/merlin.commit 2> /dev/null)" = "$MERLIN_COMMIT" ]; then PREFIX=/opt/cosmos3; fi
bash "$S/setup.sh"
export PATH="$PREFIX/venv/bin:$PATH" PYTHONPATH="$PREFIX/merlin" NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182
python -c "
import os
from huggingface_hub import snapshot_download
snapshot_download('nvidia/Cosmos3-Nano', revision=os.environ['MODEL_REVISION'], local_dir='/work/model')"
mkdir -p /work/out
# COSMOS3_GEN_ATTN_NKI / COSMOS3_VAE_NEURON come from the Job's own env (see kubernetes/cosmos3-nano-job.yaml);
# this fork's own README documents the full set of opt-in flags.
echo "[POD] COSMOS3_GEN_ATTN_NKI=${COSMOS3_GEN_ATTN_NKI:-0} COSMOS3_VAE_NEURON=${COSMOS3_VAE_NEURON:-0}"
rc=0
python -m merlin.serving.cosmos3_nano.neuron.generate --model /work/model --prompt "$PROMPT" \
  --height 480 --width 832 --frames 1 --out /work/out/out.png --json /work/out/generate.json || rc=$?
python "$S/pod_result.py" --exit-code "$rc" --out-dir /work/out --merlin "$PREFIX/merlin"
python "$S/result_line.py" /work/out/result.json "$S"
