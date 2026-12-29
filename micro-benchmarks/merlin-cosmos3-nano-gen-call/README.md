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
| `result.py` | Combines the rounds into the result and its checks |

## What is measured

| `CALLS` | Request | Transformer tokens |
|---|---|---|
| `t2i256` | text to image, 256 x 256 | 123 / 108 (conditional / unconditional) |
| `t2i480` | text to image, 832 x 480 | 449 / 434 |
| `t2v480_93` | text to video, 832 x 480, 93 frames | 9436 / 9423 |

The inputs are the first two transformer calls (conditional and unconditional) of a real request, captured from the unmodified diffusers pipeline on the CPU. Each process first runs every call once, untimed: this compiles the graphs, fills the prompt's K/V cache and gives the output that is compared with FP32. It then times `REPS` calls (default 10) of each, as in later denoising steps. Every timed call gets its own input (the captured latents plus seeded noise), and its output is compared between the two commits, so neither side can gain by reusing an earlier result.

`ROUNDS` rounds (default 5) run one process group per commit and swap the order every round. The reported time is the median of the per-round medians, wall clock on rank 0: it includes the host work of the call. `BASE_FLAGS` and `HEAD_FLAGS` set environment switches of merlin for one side, so an opt-in path can be compared with the default at the same commit.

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

A head that is slower still passes: read `change_pct`.

## Verified environment

No run is recorded yet.
