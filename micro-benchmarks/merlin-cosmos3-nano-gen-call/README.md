# merlin Cosmos3-Nano: A/B timing of the Generator's transformer call on one Trainium2 chip

[merlin](https://github.com/uw-syfi/merlin) (Apache-2.0) runs NVIDIA's [`nvidia/Cosmos3-Nano`](https://huggingface.co/nvidia/Cosmos3-Nano) on one `trn2.3xlarge` chip, tensor-parallel over its four logical cores ([`merlin/serving/cosmos3_nano`](https://github.com/uw-syfi/merlin/tree/305ac2a5529eae006a82f22d624bbcb1d8c5d7f21668a2aeff9a18eb0427648c/merlin/serving/cosmos3_nano)). One image or video takes 70 calls of its transformer, so the time of that call decides the latency. This benchmark times it at two merlin commits, through all 36 layers with the real weights, and checks both against an FP32 reference. To see the model run, use the example in [`examples/inference/merlin/cosmos3_nano`](../../examples/inference/merlin/cosmos3_nano/README.md) instead.

It carries no model or kernel code of its own (see [model-support-policy.md](../../docs/model-support-policy.md)): changes are made in merlin and named here by commit. The closest sibling, [`merlin-ergo-moe-prefill`](../merlin-ergo-moe-prefill/README.md), times one kernel of another model on one core with random weights; this one needs the checkpoint, the CPU reference and all four cores.

| File | Purpose |
|---|---|
| `run.sh` | Runs the Job on the current `kubectl` context through [`examples/common/run_example.py`](../../examples/common/run_example.py) and writes `merlin-cosmos3-nano-gen-call-result.json` |
| `kubernetes/merlin-cosmos3-nano-gen-call-job.yaml` | One pod with one Neuron device, in the public Neuron SDK 2.33 inference image pinned by digest |
| `ab.sh` | In the pod: checks out both commits, downloads the checkpoint, prepares the inputs, runs the rounds |
| `gold.py` | FP32 outputs of the captured calls from merlin's CPU reference |
| `bench.py` | One process group for one commit: runs every call and times it |
| `decode_ref.py`, `decode_bench.py` | With `DECODE=1`: the video's latents, today's CPU decode and its FP32 reference; the decode on the chip |
| `result.py` | Combines the rounds into the result and its checks |
| `results/` | Result files of the verified runs |

## What is measured

| `CALLS` | Request | Transformer tokens |
|---|---|---|
| `t2i256` | text to image, 256 x 256 | 123 / 108 (conditional / unconditional) |
| `t2i480` | text to image, 832 x 480 | 449 / 434 |
| `t2v480_93` | text to video, 832 x 480, 93 frames | 9436 / 9423 |

The inputs are the first two transformer calls (conditional and unconditional) of a real request, captured from the unmodified diffusers pipeline on the CPU. Each process first runs every call once, untimed: this compiles the graphs, fills the prompt's K/V cache and gives the output that is compared with FP32. It then times `REPS` calls (default 10) of each, as in later denoising steps. Every timed call gets its own input (the captured latents plus seeded noise), and its output is compared between the two commits, so neither side can gain by reusing an earlier result.

`ROUNDS` rounds (default 5) run one process group per commit and swap the order every round. The reported time is the median of the per-round medians, wall clock on rank 0: it includes the host work of the call. `BASE_FLAGS` and `HEAD_FLAGS` set environment switches of merlin for one side, so an opt-in path can be compared with the default at the same commit.

### The video decode (`DECODE=1`)

After the 70 calls, merlin decodes the latents to frames with the Wan2.2 VAE on the host CPU. `DECODE=1` also times that decode for a head that can run it on the chip, that is, one with `neuron/vae.py`. The latents come from encoding a 93-frame 832 x 480 clip that pans over one of merlin's sample pictures. Both numbers are wall clock from latents on the host to frames on the host: the CPU decode is timed once, the chip in `DECODE_ROUNDS` process groups (default 3) with three decodes each. The accuracy is compared on the first 29 frames. The first decode compiles for about 20 minutes and is not timed.

## Prerequisites

- An EKS cluster with a `trn2.3xlarge` node group that has the Neuron device plugin and the `aws.amazon.com/neuron` taint, for example the one [`architectures/amazon-eks`](../../architectures/amazon-eks/README.md) creates, with about 150 GB of free node disk.
- Outbound HTTPS from the pod to `public.ecr.aws`, GitHub, PyPI and the Hugging Face Hub.
- On the machine that runs `run.sh`: Python 3, `git` and `kubectl` (see [examples/common](../../examples/common/README.md)).

## Run

```bash
export KUBE_CONTEXT=$(kubectl config current-context)
export RESULT_DIR=$HOME/awsome-aws-neuron-results
export MERLIN_BASE=305ac2a5529eae006a82f22d624bbcb1d8c5d7f21668a2aeff9a18eb0427648c
export MERLIN_HEAD=<branch or commit>
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron
micro-benchmarks/merlin-cosmos3-nano-gen-call/run.sh
```

`MERLIN_HEAD_REPO` names the repository `MERLIN_HEAD` is fetched from (default: merlin's own). The FP32 reference of the video call runs on the host CPU and is the slowest part of the preparation; `CALLS=t2i256,t2i480` leaves it out.

## The result file

Besides the fields every example writes (see [examples/common](../../examples/common/README.md)), the result holds both commits and their flags and, per call, `base_ms`, `head_ms`, their ranges over the rounds, `change_pct`, each side's relative error against FP32, head's largest difference from base over the timed calls, and `bitwise_equal`.

| Check | Statement |
|---|---|
| `every_call_measured_every_round` | Every call has one median per round on both sides |
| `head_error_vs_fp32_at_most_1.1x_base` | Head is at most 1.1 times as far from the FP32 reference as base |
| `head_agrees_with_base_on_every_timed_call` | Head's output of every timed call is within 2.5 times base's FP32 error of base's output |
| `ranks_hold_identical_states` | All four ranks return bit-identical hidden states, on both sides |
| `decode_error_vs_fp32_at_most_0.01` | With `DECODE=1`: the decoded frames are within 1% (relative L2) of the FP32 CPU decode |
| `decode_every_timed_clip_complete` | With `DECODE=1`: every timed decode returns 93 finite frames |

A head that is slower still passes: read `change_pct`.

## Verified environment

The head of this run is a stack of three commits on a fork of merlin that are not upstream: less host work per call, an NKI attention kernel for the Generator (`COSMOS3_GEN_ATTN_NKI=1`) and BF16 all-reduces (`COSMOS3_GEN_AR_BF16=1`, which trades some accuracy for time). To repeat it, add to the block under [Run](#run):

```bash
export MERLIN_HEAD_REPO=https://github.com/littlemex/merlin.git
export MERLIN_HEAD=b70d807f0f9866b03645fc454988950b86c01c148d7e93b2181f4332a276036c
export HEAD_FLAGS=COSMOS3_GEN_ATTN_NKI=1,COSMOS3_GEN_AR_BF16=1
```

The second row adds the video decode. Its head stacks two more commits on the same fork: no VAE encode of the blank clip of a request without an input image, and the VAE decoder on the chip. For it, change and add:

```bash
export MERLIN_HEAD=61f7519d244bacee93ad7ae82ffd1af8ae89768c66504d688e024804260551c1
export DECODE=1
export ROUNDS=3
```

| Date | Neuron SDK | Image | Instance | Orchestrator | Upstream | Result | Verified in |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-29 | 2.33 (`neuronx-cc` 2.28.7631.0+8f7b0cf5) | `pytorch-inference-vllm-neuronx@sha256:b9a9015b…` | `trn2.3xlarge`, 1 node, Spot | Amazon EKS 1.36 | merlin `305ac2a5529e` (base) vs `b70d807f0f98` (head) | one transformer call, conditional pass: 93 frames 2656 to 710 ms (-73%), 480p image 79 to 41 ms (-48%), 256p image 32 to 18 ms (-44%); error against FP32 no larger than base's on all six calls; all checks passed; 38 minutes: [result](./results/2026-12-29/merlin-cosmos3-nano-gen-call-result.json) | commit `a8107436` (`tree_clean: true`) |
| 2026-12-29 | 2.33 (`neuronx-cc` 2.28.7631.0+8f7b0cf5) | `pytorch-inference-vllm-neuronx@sha256:b9a9015b…` | `trn2.3xlarge`, 1 node, Capacity Block | Amazon EKS 1.36 | merlin `305ac2a5529e` (base) vs `61f7519d244b` (head) | VAE decode of a 93-frame clip: 393 s on the host CPU (6 threads, one run) to 2.26 s on the chip, error against FP32 0.00182 (CPU 0.00183); transformer call, 93 frames, conditional: 2663 to 715 ms; all checks passed; 55 minutes: [result](./results/2026-12-29/merlin-cosmos3-nano-gen-call-decode-result.json) | commit `8f559e43` (`tree_clean: true`) |
