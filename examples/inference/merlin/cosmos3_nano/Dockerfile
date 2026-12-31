# Optional: the image of the EKS Job with merlin and its Python dependencies already installed (the checkpoint is not in
# it). Build from this directory, push it to your registry and pass it to run-eks.sh as COSMOS3_IMAGE=<image>@sha256:...
FROM public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b
# Pins littlemex/merlin (a fork of uw-syfi/merlin), branch perf/cosmos3-request -- see the README's
# "Opt-in performance flags on this fork" for what this branch carries.
ARG MERLIN_COMMIT=118f06e98066746df86d0bee8fcad5532aa154195eba37ed52322f363b9ed524
USER root
COPY setup.sh requirements-eks.txt /tmp/setup/
RUN PREFIX=/opt/cosmos3 MERLIN_COMMIT=$MERLIN_COMMIT bash /tmp/setup/setup.sh \
 && chmod -R a+rX /opt/cosmos3 && git config --system --add safe.directory /opt/cosmos3/merlin && rm -r /tmp/setup
