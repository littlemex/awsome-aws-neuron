# Model support policy

This repository is a collection of **reference implementations**: deployable
architectures and runnable examples that show how to train or serve models
on AWS Trainium and AWS Inferentia. It is not a place to add support for a
new model.

## What does not go here

- Model definitions (a new `modeling_*.py`, a new attention or MoE kernel
  implementation, a new operator).
- Ports of a model to a serving engine or training framework (for example,
  adding a model to the vLLM Neuron plugin, or to NxD Inference/NxD
  Training).
- Any change that patches a model or operator implementation in place,
  however it is packaged: a `sed` substitution, a local patch, or an
  import-time monkeypatch. If it alters what a model or operator computes,
  it is a port, and it does not belong here.

Model and operator work belongs upstream, in the project that owns the
model or the runtime: for example [vLLM](https://github.com/vllm-project/vllm),
the [AWS Neuron SDK](https://github.com/aws-neuron) plugins, or the
framework that defines the model.

## What does go here

A reference implementation in this repository is allowed to depend on a
model port once it exists upstream. The dependency is expressed as:

- A **pinned commit** of the upstream repository (not a branch, not
  `latest`), or a **pinned container image digest** (`...@sha256:...`)
  built from one, and
- A **link to the upstream pull request or commit** that added the model
  support being used.

This keeps the Neuron-specific delta in this repository small: it shows
how to run the model at a given scale, on given hardware, with a given
orchestrator — not how the model works internally.

## Integration patches

An example may carry a patch against an upstream *framework* that cannot yet
run on Neuron. The patch may only change where and how the framework runs
(device or platform selection, process and resource placement, weight
transfer), never model definitions, operators or kernels. It must:

1. be a file under `patches/` in the example, applied with `git apply` to a
   pinned upstream commit;
2. be described in the example's README: each change, the files it touches,
   and why it is needed;
3. link the upstream issue or pull request that proposes it, or, until one
   is filed, an issue in this repository that tracks it;
4. keep the upstream project's license, which the README names; and
5. be deleted, with the pin moved, once upstream carries the change.

## Why

Model and operator code changes fast and needs a single home with its own
maintainers, its own test suite, and its own review bar. Duplicating it
here would mean two copies drifting apart, with no way to tell which one a
user is actually running. Pinning instead of vendoring keeps this
repository honest about what it is: a set of examples of using already-
supported models, not a second implementation of them.
