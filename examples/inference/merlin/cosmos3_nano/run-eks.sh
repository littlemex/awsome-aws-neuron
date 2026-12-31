#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes cosmos3-nano-result.json; see ../../../common/run_example.py.
#   ./run-eks.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1, ALLOW_DIRTY=1 and PROMPT are optional
#   COSMOS3_IMAGE=<registry>/<name>@sha256:... ./run-eks.sh   uses an image built from ./Dockerfile (no install in the pod)
#   COSMOS3_GEN_ATTN_NKI=0 or COSMOS3_VAE_NEURON=0   override the manifest's own default of "1" for either flag
#       (see "Opt-in performance flags on this fork" in the README); left unset, the manifest's default applies
set -euo pipefail
cd "$(dirname "$0")"
# Neuron SDK 2.33 with libtorch-neuronx-lite, NKI and neuronx-cc; the pod installs merlin on top of it.
export COSMOS3_IMAGE=${COSMOS3_IMAGE:-public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b}
exec python3 ../../../common/run_example.py --job-file kubernetes/cosmos3-nano-job.yaml \
  --configmap cosmos3-nano-scripts --file pod.sh --file setup.sh --file pod_result.py --file requirements-eks.txt \
  --placeholder COSMOS3_IMAGE --pass-env PROMPT --pass-env COSMOS3_GEN_ATTN_NKI --pass-env COSMOS3_VAE_NEURON \
  --timeout 5400
