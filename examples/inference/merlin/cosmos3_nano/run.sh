#!/usr/bin/env bash
# Runs merlin's Cosmos3-Nano Generator end to end on one trn2.3xlarge chip and writes cosmos3-nano-result.json.
# This is an offline T2I generation smoke test, not a served endpoint.
#
# This is a single EC2 instance with no Kubernetes, so it does not go through ../../../common/run_example.py
# (that tool collects its evidence from a kubectl context); write_result.py collects the same evidence directly
# on the host instead. See the README's "Verified environment" table for Orchestrator: EC2.
#
#   ./run.sh
#
# Environment (all optional; shown values are the defaults):
#   VENV_PYTHON=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_4_0/bin/python3
#       The Neuron venv already on the instance -- specifically the vLLM inference venv, not the torch_neuronx
#       training one (see "Prerequisites" in the README for why; cosmos3_nano never imports torch_neuronx, and
#       this AMI's vLLM inference venv does not have it). Not modified beyond installing merlin's own extras
#       plus accelerate/psutil (see ACCELERATE_VERSION/PSUTIL_VERSION below); torch, nki, numpy and
#       libtorch_neuronx_lite are pinned to their already-installed versions for that install and re-checked
#       afterwards -- but transformers, safetensors, huggingface_hub and the like are not, so a venv already
#       shared with other work can still see those move.
#   MERLIN_REPO=$HOME/awsome-aws-neuron-merlin-checkout   where merlin is (or will be) checked out
#   MERLIN_COMMIT=118f06e98066746df86d0bee8fcad5532aa154195eba37ed52322f363b9ed524
#       pinned commit of https://github.com/littlemex/merlin (Apache-2.0), a fork of https://github.com/uw-syfi/merlin.
#       This is the tip of branch perf/cosmos3-request, which carries verified but not yet upstreamed Trainium2
#       performance work for merlin/serving/cosmos3_nano (opt-in NKI attention for the gen transformer path, BF16
#       all-reduces, a long-call attention kernel with a token split across ranks, FP8 for the gen MLP/attention
#       projections, and an on-device Wan2.2 VAE decode) -- see "Opt-in performance flags on this fork" below and
#       the fork's own README at this commit for the design. This is a 64-character ID, not a typo: merlin's
#       GitHub repository uses the sha256 object format, not the usual 40-character sha1. Re-verify this pin
#       (merlin/serving/cosmos3_nano has not changed since) before trusting an old copy of this file.
#   MODEL_PATH=$HOME/cosmos3-nano-weights  where the nvidia/Cosmos3-Nano checkpoint is (or will be) placed
#   MODEL_REVISION=2cb71cf6eccc2a8146b1fe1de958835cdb6266d1   pinned revision of the HF Hub repo
#   ACCELERATE_VERSION=1.16.0, PSUTIL_VERSION=7.2.2
#       diffusers' low_cpu_mem_usage path needs both at runtime even though neither is a declared dependency of
#       merlin's cosmos3_nano extras (confirmed on real hardware: generate.py fails on import without them)
#   RESULT_DIR=$HOME/awsome-aws-neuron-results
#   ALLOW_DIRTY=1   run even with uncommitted changes under this example directory; the result then has tree_clean: false
#   COSMOS3_GEN_ATTN_NKI=1, COSMOS3_VAE_NEURON=1   on by default (see "Opt-in performance flags" in the README);
#       set either to 0 to run the unmodified upstream path instead
#
# Set these two only on an instance with no outbound internet access (see "Restricted networks" in the README);
# otherwise merlin's extras come from PyPI and the weights from the Hugging Face Hub as usual:
#   WHEELS_PRESIGNED_URL    a GET URL for a .tar.gz of wheels for merlin's ".[cosmos3_nano,cosmos3_nano_ref]"
#                           plus accelerate/psutil at the versions above and the PEP 517 build backend
#   WEIGHTS_PRESIGNED_URL   a GET URL for a plain (not gzipped) .tar of the nvidia/Cosmos3-Nano checkout
set -euo pipefail
cd "$(dirname "$0")"
EXAMPLE_DIR="$(pwd)"

VENV_PYTHON="${VENV_PYTHON:-/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_4_0/bin/python3}"
MERLIN_REPO="${MERLIN_REPO:-$HOME/awsome-aws-neuron-merlin-checkout}"
MERLIN_COMMIT="${MERLIN_COMMIT:-118f06e98066746df86d0bee8fcad5532aa154195eba37ed52322f363b9ed524}"
MERLIN_BRANCH="${MERLIN_BRANCH:-perf/cosmos3-request}"  # documentation only: the commit above is what is actually checked out
MODEL_PATH="${MODEL_PATH:-$HOME/cosmos3-nano-weights}"
MODEL_REVISION="${MODEL_REVISION:-2cb71cf6eccc2a8146b1fe1de958835cdb6266d1}"
RESULT_DIR="${RESULT_DIR:-$HOME/awsome-aws-neuron-results}"
# Resolve these against the original working directory: the script cds twice below, and a relative RESULT_DIR
# (or MERLIN_REPO / MODEL_PATH) must not come to mean something else partway through.
[ "${RESULT_DIR:0:1}" = "/" ] || RESULT_DIR="$EXAMPLE_DIR/$RESULT_DIR"
[ "${MERLIN_REPO:0:1}" = "/" ] || MERLIN_REPO="$EXAMPLE_DIR/$MERLIN_REPO"
[ "${MODEL_PATH:0:1}" = "/" ] || MODEL_PATH="$EXAMPLE_DIR/$MODEL_PATH"
mkdir -p "$RESULT_DIR"
RESULT_FILE="$RESULT_DIR/cosmos3-nano-result.json"
OUT_IMAGE="$RESULT_DIR/cosmos3-nano-out.png"
GENERATE_LOG="$RESULT_DIR/cosmos3-nano-generate.log"
rm -f "$RESULT_FILE" "$OUT_IMAGE" "$GENERATE_LOG"  # a crash below must not leave a stale "passed" result in place
# neuronx-cc is spawned by name (posix_spawn), not by path, so the venv's bin/ must be on PATH for every step below.
VENV_BIN="$(dirname "$VENV_PYTHON")"
export PATH="$VENV_BIN:$PATH"

echo "[RUN] checking this example's own checkout for uncommitted changes (the result records what ran)"
# "-C $EXAMPLE_DIR" already makes git's cwd this directory, so the pathspec below is relative to it, not to the
# repo root -- passing the repo-root-relative prefix here too would make git look for a doubly-nested path.
EXAMPLE_STATUS="$(git -C "$EXAMPLE_DIR" status --porcelain -- .)"
if [ -n "$EXAMPLE_STATUS" ] && [ "${ALLOW_DIRTY:-}" != "1" ]; then
  echo "[ERROR] $EXAMPLE_DIR has uncommitted changes; commit them, or set ALLOW_DIRTY=1 for a run whose result" \
       "records tree_clean: false" >&2
  exit 1
fi

echo "[RUN] checking the Neuron SDK already on the instance (this example does not install it)"
test -x "$VENV_PYTHON" || { echo "[ERROR] $VENV_PYTHON not found -- pass VENV_PYTHON=<path to a Neuron venv's python3>" >&2; exit 1; }
"$VENV_PYTHON" -c "import torch, nki" || {
  echo "[ERROR] $VENV_PYTHON cannot import torch / nki -- this is not a Neuron venv" >&2; exit 1; }
# Not torch_neuronx: merlin/serving/cosmos3_nano never imports it (confirmed by grep and by a real run), and
# on this AMI the vLLM inference venv that has libtorch_neuronx_lite (checked just below) does not have it --
# it is only in the separate torch_neuronx training venv, which in turn has no libtorch_neuronx_lite.
"$VENV_PYTHON" -c "import libtorch_neuronx_lite" || {
  echo "[ERROR] $VENV_PYTHON cannot import libtorch_neuronx_lite, which merlin's neuron/launch.py needs" \
       "unconditionally -- on this AMI that package is only in the vLLM inference venv" \
       "(aws_neuronx_venv_pytorch_inference_vllm_*), not the torch_neuronx training venv; pass VENV_PYTHON=" \
       "pointing at that one" >&2
  exit 1
}
NEURONX_CC="$VENV_BIN/neuronx-cc"
test -x "$NEURONX_CC" || { echo "[ERROR] no neuronx-cc next to $VENV_PYTHON (checked $NEURONX_CC) -- this example compiles device graphs and cannot run without it" >&2; exit 1; }
NEURONX_CC_VERSION="$("$NEURONX_CC" --version 2>&1)"
echo "[RUN] neuronx-cc version: $NEURONX_CC_VERSION (merlin's cosmos3_nano docs were brought up against 2.28.x; later SDKs are expected to work too)"

echo "[RUN] snapshotting the venv's own torch/nki/libtorch_neuronx_lite/numpy versions, to constrain the install below to not move them"
CONSTRAINTS_FILE="$(mktemp)"
# All four were just confirmed importable (torch, nki, libtorch_neuronx_lite above); a missing
# metadata.version() for any of them is not "not installed", it is the package metadata disagreeing with what
# actually imports, so this stops rather than installing with one of them unpinned.
"$VENV_PYTHON" -c "
from importlib.metadata import version
for n in ('torch', 'libtorch-neuronx-lite', 'nki', 'numpy'):
    print(f'{n}=={version(n)}')
" > "$CONSTRAINTS_FILE" || { echo "[ERROR] expected package metadata (torch/libtorch-neuronx-lite/nki/numpy) missing even though the import checks above passed -- investigate before proceeding" >&2; exit 1; }
cat "$CONSTRAINTS_FILE"

echo "[RUN] checking out merlin $MERLIN_COMMIT (littlemex/merlin, branch $MERLIN_BRANCH) at $MERLIN_REPO"
if [ -d "$MERLIN_REPO/.git" ]; then
  MERLIN_STATUS="$(git -C "$MERLIN_REPO" status --porcelain)"
  [ -z "$MERLIN_STATUS" ] || { echo "[ERROR] $MERLIN_REPO has uncommitted changes; this example does not touch an existing merlin checkout with local work -- point MERLIN_REPO elsewhere" >&2; exit 1; }
else
  git clone --quiet https://github.com/littlemex/merlin.git "$MERLIN_REPO"
fi
git -C "$MERLIN_REPO" cat-file -e "$MERLIN_COMMIT^{commit}" 2>/dev/null || git -C "$MERLIN_REPO" fetch --quiet origin "$MERLIN_COMMIT"
git -C "$MERLIN_REPO" checkout --quiet --detach "$MERLIN_COMMIT"

# diffusers' low_cpu_mem_usage / keep_in_fp32_modules path (used when it loads the Cosmos3Omni pipeline, even
# though neuron/generate.py never sets this itself) needs accelerate and psutil at runtime; neither is declared
# in merlin's pyproject.toml extras, so pip would not otherwise install them (confirmed on real hardware).
ACCELERATE_VERSION="${ACCELERATE_VERSION:-1.16.0}"
PSUTIL_VERSION="${PSUTIL_VERSION:-7.2.2}"
echo "[RUN] installing merlin's cosmos3_nano extras into $VENV_PYTHON, pinned so torch/numpy/libtorch_neuronx_lite do not move"
if [ -n "${WHEELS_PRESIGNED_URL:-}" ]; then
  rm -rf /tmp/cosmos3_wheels /tmp/cosmos3_wheels.tar.gz
  curl -fsSL -o /tmp/cosmos3_wheels.tar.gz "$WHEELS_PRESIGNED_URL"
  mkdir -p /tmp/cosmos3_wheels
  tar -xzf /tmp/cosmos3_wheels.tar.gz -C /tmp/cosmos3_wheels
  ( cd "$MERLIN_REPO" && "$VENV_PYTHON" -m pip install --no-build-isolation --no-index --find-links=/tmp/cosmos3_wheels \
      -c "$CONSTRAINTS_FILE" -e ".[cosmos3_nano,cosmos3_nano_ref]" )
  "$VENV_PYTHON" -m pip install --no-index --find-links=/tmp/cosmos3_wheels \
      "accelerate==$ACCELERATE_VERSION" "psutil==$PSUTIL_VERSION"
  rm -rf /tmp/cosmos3_wheels /tmp/cosmos3_wheels.tar.gz
else
  ( cd "$MERLIN_REPO" && "$VENV_PYTHON" -m pip install -c "$CONSTRAINTS_FILE" -e ".[cosmos3_nano,cosmos3_nano_ref]" )
  "$VENV_PYTHON" -m pip install "accelerate==$ACCELERATE_VERSION" "psutil==$PSUTIL_VERSION"
fi
rm -f "$CONSTRAINTS_FILE"
"$VENV_PYTHON" -c "import torch, nki, libtorch_neuronx_lite" || {
  echo "[ERROR] torch / nki / libtorch_neuronx_lite no longer import after installing merlin's extras" >&2; exit 1; }

echo "[RUN] placing the nvidia/Cosmos3-Nano checkpoint (OpenMDW 1.1, no token needed) at $MODEL_PATH, revision $MODEL_REVISION"
if [ -n "${WEIGHTS_PRESIGNED_URL:-}" ]; then
  if [ -f "$MODEL_PATH/model_index.json" ]; then
    echo "[RUN] already present (model_index.json found), skipping -- the sanity check below still verifies it"
  else
    mkdir -p "$MODEL_PATH"
    rm -f /tmp/cosmos3_weights.tar
    curl -fsSL -o /tmp/cosmos3_weights.tar "$WEIGHTS_PRESIGNED_URL"
    tar -xf /tmp/cosmos3_weights.tar -C "$MODEL_PATH"
    rm -f /tmp/cosmos3_weights.tar
  fi
else
  # snapshot_download resumes a partial download and is a no-op when every file of this revision is already
  # present, so this is safe to call on every run rather than guessing completeness from one file's existence.
  "$VENV_PYTHON" -m pip install -q "huggingface_hub>=0.25"
  "$VENV_PYTHON" - "$MODEL_PATH" "$MODEL_REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download
path, revision = sys.argv[1], sys.argv[2]
print(snapshot_download("nvidia/Cosmos3-Nano", revision=revision, local_dir=path))
PY
fi

echo "[RUN] sanity-checking the checkpoint against model/config.py + model/weights.py (CPU, no Neuron needed)"
( cd "$MERLIN_REPO" && "$VENV_PYTHON" - "$MODEL_PATH" <<'PY'
import sys
from merlin.serving.cosmos3_nano.model.config import Cosmos3Config
from merlin.serving.cosmos3_nano.model.weights import Source
model_path = sys.argv[1]
cfg = Cosmos3Config.from_json(model_path)
print("config OK:", cfg.hidden_size, cfg.num_hidden_layers, "layers, vocab", cfg.vocab_size)
print(len(list(Source(model_path).keys())), "tensors found in checkpoint")
PY
)

COSMOS3_GEN_ATTN_NKI="${COSMOS3_GEN_ATTN_NKI:-1}"
COSMOS3_VAE_NEURON="${COSMOS3_VAE_NEURON:-1}"
STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "[RUN] running the Generator (T2I 480x832, TP=4 over the chip's 4 logical cores) -- this compiles graphs on first use"
echo "[RUN] NEURON_RT_ROOT_COMM_ID is the gloo rendezvous address neuron/launch.py's SPMD launcher binds to; TP=4 is fixed by the chip (one rank per logical NeuronCore), not a flag"
echo "[RUN] COSMOS3_GEN_ATTN_NKI=$COSMOS3_GEN_ATTN_NKI COSMOS3_VAE_NEURON=$COSMOS3_VAE_NEURON -- this fork's two opt-in flags that do not need a second checkpoint; see the README for the full list"
set +e
( cd "$MERLIN_REPO" && NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 \
    COSMOS3_GEN_ATTN_NKI="$COSMOS3_GEN_ATTN_NKI" COSMOS3_VAE_NEURON="$COSMOS3_VAE_NEURON" \
    "$VENV_PYTHON" -m merlin.serving.cosmos3_nano.neuron.generate \
    --model "$MODEL_PATH" --height 480 --width 832 --frames 1 --out "$OUT_IMAGE" ) 2>&1 | tee "$GENERATE_LOG"
GENERATE_EXIT=${PIPESTATUS[0]}
set -e
FINISHED=$(date -u +%Y-%m-%dT%H:%M:%SZ)

RESULT_ARGS=(--out "$RESULT_FILE" --started "$STARTED" --finished "$FINISHED" \
  --merlin-repo "$MERLIN_REPO" --merlin-commit-pin "$MERLIN_COMMIT" --merlin-branch "$MERLIN_BRANCH" \
  --generate-exit-code "$GENERATE_EXIT" --generate-log "$GENERATE_LOG" --out-image "$OUT_IMAGE")
[ "${ALLOW_DIRTY:-}" = "1" ] && RESULT_ARGS+=(--allow-dirty)
"$VENV_PYTHON" write_result.py "${RESULT_ARGS[@]}"
