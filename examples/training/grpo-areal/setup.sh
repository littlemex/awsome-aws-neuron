#!/usr/bin/env bash
# Installs AReaL with this example's Neuron patch into the running container.
# Usage: setup.sh <rollout|trainer>. Both containers install the same packages;
# the container's own torch, vLLM and Ray versions are kept as constraints.
set -euo pipefail
AREAL_REPO=https://github.com/inclusionAI/AReaL.git
AREAL_COMMIT=792554ffe7a50fbcde5c66ab843eeb46737fffd2

pip freeze | grep -iE '^(torch|torch-neuronx|torch-xla|numpy|vllm|vllm-neuron|transformers|ray)==' > /tmp/constraints.txt
git clone --quiet "$AREAL_REPO" /opt/AReaL
git -C /opt/AReaL checkout --quiet "$AREAL_COMMIT"
git -C /opt/AReaL apply /opt/grpo/areal-neuron.patch
cd /opt/AReaL
python3 - > /tmp/areal-requirements.txt <<'PY'
import re
import tomllib

deps = tomllib.load(open("pyproject.vllm.toml", "rb"))["project"]["dependencies"]
# GPU-only stacks and the packages the Neuron containers already provide.
skip = re.compile(
    r"^(torch|torchaudio|torchvision|vllm|sglang|flash|flashinfer|deepspeed|megatron|transformer.engine|apex|nvidia"
    r"|cupy|triton|liger|xformers|mbridge|kernels|torchao|deep.ep|nixl|mooncake|transformers)\b",
    re.I,
)
for req in deps:
    name = re.split(r"[ ;<>=!~\[]", req, maxsplit=1)[0]
    if not skip.match(name):
        print(req.split(";")[0].strip())
PY
pip install --quiet -c /tmp/constraints.txt -c "/opt/grpo/constraints-$1.txt" -r /tmp/areal-requirements.txt
# AReaL declares Python < 3.13; the Neuron containers use Python 3.14.
pip install --quiet --no-deps --ignore-requires-python -e .
python3 - "$1" <<'PY'
import sys

import areal.infra.platforms as p

print("[SETUP] AReaL platform:", p.current_platform.device_type)
if sys.argv[1] == "trainer":
    open("/work/trainer.device", "w").write(p.current_platform.device_type)
# Without a Neuron device AReaL falls back to its CPU platform and would train on the host.
if sys.argv[1] == "trainer" and p.current_platform.device_type != "neuron":
    sys.exit("[SETUP] the trainer has no Neuron device")
PY
# The installed packages; constraints-<side>.txt is made from these lines of a verified run.
pip freeze | sed "s/^/[FREEZE $1] /"
