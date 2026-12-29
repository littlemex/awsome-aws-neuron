# vibesys on Trainium2: Neuron SDK with torch-neuronx and NKI, plus Claude Code and vibesys.
FROM public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04@sha256:b348b5ff5df62eba946f671e7ffd298fd0fd5ae34862529208854aeb4b5a12a8
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --chmod=755 setup.sh run-vibesys.sh verify.py /opt/vibesys-trn2/
COPY patches /opt/vibesys-trn2/patches
# setup.sh builds vibesys-cli from source: the released 0.3.0 has no Neuron placements. Use the released
# CLI again once one has them: https://github.com/uw-syfi/vibesys/issues/4381
RUN PREFIX=/opt/vibesys-trn2 /opt/vibesys-trn2/setup.sh
# The version setup.sh installs (CLAUDE_VERSION), readable without running the image.
LABEL com.anthropic.claude-code.version="2.1.348"
# The base image already has uid 1000 (ubuntu).
ENV HOME=/home/ubuntu
USER 1000
WORKDIR /home/ubuntu
