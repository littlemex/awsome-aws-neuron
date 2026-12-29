# Optional: the image of the EKS Job with merlin and its Python dependencies already installed (the checkpoint is not in
# it). Build from this directory, push it to your registry and pass it to run-eks.sh as COSMOS3_IMAGE=<image>@sha256:...
FROM public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b
ARG MERLIN_COMMIT=305ac2a5529eae006a82f22d624bbcb1d8c5d7f21668a2aeff9a18eb0427648c
USER root
COPY setup.sh requirements-eks.txt /tmp/setup/
RUN PREFIX=/opt/cosmos3 MERLIN_COMMIT=$MERLIN_COMMIT bash /tmp/setup/setup.sh \
 && chmod -R a+rX /opt/cosmos3 && git config --system --add safe.directory /opt/cosmos3/merlin && rm -r /tmp/setup
