# Cosmos3-Nano on one Trainium2 chip, with merlin

[merlin](https://github.com/uw-syfi/merlin) (Apache-2.0) brings up NVIDIA's
[`nvidia/Cosmos3-Nano`](https://huggingface.co/nvidia/Cosmos3-Nano) (16B omnimodal world model, OpenMDW 1.1,
no token needed) on one `trn2.3xlarge` chip, TP=4 over the chip's four LNC=2 logical cores, in
[`merlin/serving/cosmos3_nano/`](https://github.com/uw-syfi/merlin/tree/main/merlin/serving/cosmos3_nano). This
example pins [`littlemex/merlin`](https://github.com/littlemex/merlin), a fork of merlin, at the tip of branch
[`perf/cosmos3-request`](https://github.com/littlemex/merlin/tree/perf/cosmos3-request/merlin/serving/cosmos3_nano) —
see its own README at that commit for the design, the baselines and the speed-of-light analysis, and "Opt-in
performance flags on this fork" below for what the branch adds over upstream `main`. This example is the smallest
path to seeing that stack run on real Trainium2 hardware: check out the pinned commit, place the checkpoint, and
run merlin's own documented Generator command (`neuron/generate.py`, text-to-image) end to end as an offline smoke
test, on an instance (`run.sh`) or on Amazon EKS (`run-eks.sh`), each writing the evidence of the run. It does not
stand up a served endpoint and does not exercise the Reasoner (text) path, merlin's accuracy parity checks, or its
speed-of-light analysis — see merlin's own README for those.

This example only pins a commit of merlin's fork and runs its own, unmodified code: it carries no model
definitions, no operators and no patches (see [model-support-policy.md](../../../../docs/model-support-policy.md)).
Kernel and accuracy work on this stack (NKI attention, FP8 weights, the on-device VAE decode) happens in that fork,
not here, and none of it has been proposed upstream to `uw-syfi/merlin` yet.

| File | Purpose |
|---|---|
| `run.sh` | Checks the Neuron SDK already on the instance, checks out merlin at the pinned commit, installs its `cosmos3_nano` extras, places the checkpoint, runs `neuron/generate.py`, and writes the result file |
| `write_result.py` | Collects the evidence of the run (git state of this checkout and of the merlin checkout, the merlin commit that actually ran, package versions, the example's checks) into `cosmos3-nano-result.json`; run with the same Python that ran the example |

| `run-eks.sh` | Runs the same request as a Kubernetes Job on the current `kubectl` context, through [`examples/common/run_example.py`](../../../common/README.md) |
| `kubernetes/cosmos3-nano-job.yaml` | One pod with one Neuron device, as a non-root user, in the public Neuron SDK 2.33 inference image pinned by digest |
| `pod.sh`, `setup.sh`, `requirements-eks.txt`, `pod_result.py` | In the pod: install merlin at the pinned commit, download the checkpoint, generate the image, write the checks |
| `Dockerfile` | Optional: the same image with merlin already installed, for clusters that start this Job often. Not part of the verified run below, which installs merlin in the pod |
| `results/` | Result files of the verified EKS runs |

## Opt-in performance flags on this fork

Every flag below is an environment variable `neuron/generate.py` reads; none changes merlin's command-line
interface. `run.sh` and the Kubernetes manifest turn on the two that need nothing beyond the checkpoint already
in this example; the rest apply only to a longer (video) Generator call and are left off by default. See the
fork's own README and `docs/KNOWN_DEAD_ENDS.md` at the pinned commit for the design behind each one — this
example only runs them, it does not re-derive their effect.

| Flag | What it does | Needs | On by default here |
| --- | --- | --- | --- |
| `COSMOS3_GEN_ATTN_NKI=1` | NKI attention kernel for the gen (image/video) transformer path, and vision heads on the device | nothing extra | yes |
| `COSMOS3_VAE_NEURON=1` | Wan2.2 VAE decode on the chip instead of the host CPU | nothing extra | yes |
| `COSMOS3_VAE_NKI=1` | an additional NKI kernel inside the VAE decode | `COSMOS3_VAE_NEURON=1` | no — the fork's own docs flag the compiled graph around this kernel as fragile under some compiler options; off by default upstream in the fork too |
| `COSMOS3_GEN_AR_BF16=1` | gen-layer all-reduces in BF16 instead of FP32, for calls above 512 padded tokens (a video, not this example's single image) | nothing extra | no — trades accuracy for time; no effect on this example's image call |
| `COSMOS3_GEN_SPLIT=0` | turns off the token-split gen layers that `COSMOS3_GEN_FP8` below needs | — | n/a — only relevant once `COSMOS3_GEN_FP8` is set |
| `COSMOS3_GEN_FP8=<dir>` | FP8 for the seven linear layers of every gen layer above 2048 padded tokens, `<dir>` = a local download of `nvidia/Cosmos3-Nano-FP8` | `COSMOS3_GEN_ATTN_NKI=1`, `COSMOS3_GEN_AR_BF16=1`, four ranks, and a second checkpoint under its own NVIDIA licence | no — needs the second checkpoint and only applies to video-length calls; trades accuracy for time |

## Run it on Amazon EKS

You need a cluster with a `trn2.3xlarge` node group that has the Neuron device plugin and the
`aws.amazon.com/neuron` taint, for example the one [`architectures/amazon-eks`](../../../../architectures/amazon-eks/README.md)
creates, with about 150 GB of free node disk; outbound HTTPS from the pod to `public.ecr.aws`, GitHub, PyPI and the
Hugging Face Hub; and Python 3, `git` and `kubectl` where you run the script.

```bash
export KUBE_CONTEXT=$(kubectl config current-context)
export RESULT_DIR=$HOME/awsome-aws-neuron-results
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron
examples/inference/merlin/cosmos3_nano/run-eks.sh
```

It ends with `$RESULT_DIR/cosmos3-nano-result.json` and exits 0 only when every check passed. `PROMPT` changes the
prompt. `NODE_SELECTOR=key=value` keeps the Job on nodes with that label. The manifest turns on
`COSMOS3_GEN_ATTN_NKI` and `COSMOS3_VAE_NEURON` (see "Opt-in performance flags on this fork" above); set either to
`0` before calling `run-eks.sh` to run the unmodified upstream path instead. To skip the install in the pod, build
the `Dockerfile`, push it to a registry the nodes can pull from, and set `COSMOS3_IMAGE=<registry>/<name>@sha256:…`.
The pod checks the generated PNG and records its size and SHA-256; the file itself goes away with the pod. To keep
it, run on an instance as below, or mount a volume of yours at `/work/out`.

## Prerequisites (on an instance)

- One `trn2.3xlarge` instance, from the AWS Deep
  Learning AMI Neuron (Ubuntu 24.04), with its **vLLM inference venv**
  (`/opt/aws_neuronx_venv_pytorch_inference_vllm_*`), not its torch_neuronx training venv — merlin's
  `cosmos3_nano` stack never imports `torch_neuronx` at all (confirmed by grep and by a real run); it goes
  through `libtorch_neuronx_lite` instead, which `neuron/launch.py` unconditionally imports, and which on this
  AMI is only bundled in the vLLM inference venv, confirmed on real hardware on two different DLAMI/Neuron SDK
  generations (the training venv has `torch_neuronx`, which this example does not need, but not
  `libtorch_neuronx_lite`, which it does). `nki` and `neuronx-cc` are the same version in both venvs. `run.sh`
  only checks that the Neuron SDK is present; it does not install it, matching merlin's own
  [`pyproject.toml`](https://github.com/uw-syfi/merlin/blob/main/pyproject.toml), which does not declare it as a
  dependency either. `pip install -e` writes into this venv's own `site-packages`, so the user running `run.sh`
  needs write access to it — do not point `VENV_PYTHON` at a second venv created from it with
  `--system-site-packages`: a venv does not see the `site-packages` of the venv that created it (venvs do not
  nest), only of the real interpreter underneath it, so a nested venv built this way loses `torch`, `nki` and
  `libtorch_neuronx_lite` entirely. `run.sh` installs straight into the venv given by `VENV_PYTHON` and pins
  `torch`, `nki`, `numpy` and `libtorch-neuronx-lite` specifically to their already-installed versions for that
  install, and re-checks them afterwards; it does not pin everything merlin's extras could touch in this venv
  (`transformers`, `safetensors`, `huggingface_hub`, …), so a venv already shared with other work can still see
  those move.
- `git` (a recent one: merlin's GitHub repository uses the sha256 object format, not the older sha1 one — see
  `MERLIN_COMMIT` in `run.sh`), and outbound internet access to GitHub, PyPI and the Hugging Face Hub (or see
  "Restricted networks" below for an instance with neither).
- About 500 GB of free disk: the checkpoint is ~32 GB BF16, plus the Neuron compiler's graph cache, which grows
  with every distinct `(kind, shape bucket)` pair compiled.

## Run it on an instance

```bash
export VENV_PYTHON=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_4_0/bin/python3   # the vLLM inference venv (see Prerequisites)
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/inference/merlin/cosmos3_nano
./run.sh
```

`run.sh` is idempotent: a merlin checkout already at the pinned commit, and a checkpoint already complete at the
pinned revision, are both left alone — re-running after a failed install or a partial download resumes rather
than restarting. `MERLIN_REPO`, `MERLIN_COMMIT`, `MODEL_PATH`, `MODEL_REVISION`, `RESULT_DIR`,
`COSMOS3_GEN_ATTN_NKI` and `COSMOS3_VAE_NEURON` are optional overrides; see the comment block at the top of
`run.sh` and "Opt-in performance flags on this fork" above for all of them and their defaults.
`NEURON_RT_ROOT_COMM_ID`
is the loopback address merlin's own SPMD launcher (`neuron/launch.py`) uses for the `gloo` rendezvous between
its one process per logical NeuronCore; TP=4 itself is fixed by the chip's four logical cores and is not a flag.
`run.sh` prints the Generator's own latency log, writes the generated image to
`$RESULT_DIR/cosmos3-nano-out.png`, and writes `$RESULT_DIR/cosmos3-nano-result.json` — the file to paste into an
issue or pull request as evidence, following
["Reproducible test results"](../../../../AGENTS.md#reproducible-test-results). It refuses to run with
uncommitted changes under this directory, or with a dirty `MERLIN_REPO`, unless `ALLOW_DIRTY=1` is set, in which
case the result records `tree_clean: false` for this directory (`MERLIN_REPO` must still be clean).

### Restricted networks

On an instance with no outbound internet access other than an S3 VPC gateway endpoint (a VPC with Block Public
Access on outbound 443, for example), pre-stage two objects in a bucket in the same Region and pass presigned
GET URLs for them:

- `WHEELS_PRESIGNED_URL`: a `.tar.gz` of wheels for merlin's `.[cosmos3_nano,cosmos3_nano_ref]` extras plus their
  PEP 517 build backend (`setuptools`, `wheel`: `pip install --no-index` still builds the editable install in an
  isolated environment, which needs them too), built on a machine with internet access with
  `pip download --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 --python-version 3.12 \
  --implementation cp --abi cp312 --only-binary=:all:`, excluding whatever the Neuron venv already has
  (`torch`, `libtorch_neuronx_lite`, `numpy`, `safetensors`, `nki`, …).
- `WEIGHTS_PRESIGNED_URL`: a plain (not gzipped — safetensors do not compress) `.tar` of a local
  `huggingface_hub` download of `nvidia/Cosmos3-Nano` at `MODEL_REVISION`, uploaded with
  `tar -cf - … | aws s3 cp - s3://…` so no ~32 GB intermediate file is needed on the machine that stages it.

With both set, `run.sh` takes neither path through PyPI or the Hugging Face Hub. This path is exercised less than
the default one above; if `pip install` still reaches out for the build backend, pass `WHEELS_PRESIGNED_URL` with
`setuptools` and `wheel` wheels included, which is what `run.sh`'s `--no-build-isolation` expects to find.
`run.sh` also installs `accelerate` and `psutil` explicitly at `ACCELERATE_VERSION`/`PSUTIL_VERSION` — neither is
a declared dependency of merlin's `cosmos3_nano` extras, but `diffusers`' `low_cpu_mem_usage` path needs both at
runtime when it loads the pipeline (confirmed on real hardware: `neuron/generate.py` fails on import without
them) — so a wheels bundle for the restricted-network path must include wheels for both too.

## Known limits

- Only the Generator's T2I path is exercised here. Image/video input (the vision encoder) and the audio/video
  tokenizers are not yet ported to Neuron upstream — see merlin's own README for the full status against its
  bring-up issue.
- The first run compiles one graph per `(kind, shape bucket)` pair; expect the first `generate.py` invocation to
  take noticeably longer than later ones, all else equal, while `neuronx-cc` compiles.
- This is a single-chip, single-request smoke path, not a load test or a served endpoint. merlin's own README
  covers accuracy (parity vs. the CPU/diffusers reference) and the speed-of-light analysis; this example does
  not re-derive either, and `write_result.py`'s image checks (expected size, not a constant color) show that a
  real image came out, not that its content is correct.
- The `MERLIN_COMMIT` pin and the two flags on by default (`COSMOS3_GEN_ATTN_NKI`, `COSMOS3_VAE_NEURON`) were
  updated to the `perf/cosmos3-request` branch without access to a Trainium2 device at the time of the update;
  only the CPU-only checks listed under "Verified environment" below were run. The row for this pin has not
  been added to that table and should be added, with the same end-to-end check as the other two rows, by
  whoever next runs this example on real hardware.

## Verified environment

| Date | Neuron SDK | AMI | Venv | Instance | Orchestrator | Upstream | Result | Verified in |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-25 | `neuronx-cc` 2.29.40821.0+49bd17bc | Deep Learning AMI Neuron (Ubuntu 24.04) | vLLM inference venv (`pytorch_inference_vllm_0_32_0_1_4_0`) | `trn2.3xlarge`, 1 node, Capacity Block | EC2 | merlin `305ac2a5529e` | `neuron/generate.py` Quickstart command (832x480 WxH, 1 frame) completed, 70 device transformer calls (`denoise_s` 7.130 = `host_s` 1.465 + `transformer_s` 5.665), image written and not constant, all 10 checks passed | commit `10e7712f` (`tree_clean: true`) |
| 2026-12-29 | 2.33 (`neuronx-cc` 2.28.7631.0+8f7b0cf5) | EKS node AMI (AL2023, Neuron) | image `pytorch-inference-vllm-neuronx@sha256:b9a9015b…` | `trn2.3xlarge`, 1 node, Spot | Amazon EKS 1.36 (`run-eks.sh`) | merlin `305ac2a5529e` | one 832x480 image, 70 device transformer calls, all 5 checks passed, 5.5 minutes including the download of the checkpoint and the first compile (image already on the node): [result](./results/2026-12-29/cosmos3-nano-result.json) | commit `a8107436` (`tree_clean: true`) |

Both rows above verify the pin this example used before `MERLIN_COMMIT` was moved to `118f06e98066746df86d0bee8fcad5532aa154195eba37ed52322f363b9ed524` (`perf/cosmos3-request`); they do not cover the fork branch. That move has not yet been run end to end on a Trainium2 device - add a third row with the same checks once it has.
