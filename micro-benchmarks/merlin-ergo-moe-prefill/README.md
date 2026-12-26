# merlin Ergo prefill MoE kernel: A/B timing on one logical NeuronCore

[merlin](https://github.com/uw-syfi/merlin) (Apache-2.0) serves Ergo on sixteen Trainium2 chips, but each of its NKI kernels runs on one logical NeuronCore and can be timed on a single `trn2.3xlarge`. This benchmark times one of them, the routed-expert prefill kernel `moe_ep_prefill` ([`merlin/serving/ergo/neuron/ops/moe_prefill_nki.py`](https://github.com/uw-syfi/merlin/blob/305ac2a5529eae006a82f22d624bbcb1d8c5d7f21668a2aeff9a18eb0427648c/merlin/serving/ergo/neuron/ops/moe_prefill_nki.py)), at two merlin commits, and checks that the second commit's output is bitwise equal to the first's. It is the measurement a change to that kernel needs before it goes upstream: same inputs, same keyword arguments as the served call, both commits interleaved on the same core.

The benchmark runs merlin's own, unmodified kernel at each commit; it carries no kernel code of its own (see [model-support-policy.md](../../docs/model-support-policy.md)). Kernel changes are made in merlin.

| File | Purpose |
|---|---|
| `run.sh` | Runs the Job on the current `kubectl` context through [`examples/common/run_example.py`](../../examples/common/run_example.py) and writes `merlin-ergo-moe-prefill-result.json` |
| `kubernetes/merlin-ergo-moe-prefill-job.yaml` | One pod with one Neuron device, in the image merlin's Ergo Dockerfile builds on (Neuron SDK 2.33, pinned by the same digest) |
| `ab.sh` | In the pod: clones merlin, checks out both commits, runs `bench.py` for each commit in turn for `ROUNDS` rounds |
| `bench.py` | One process for one commit: builds the inputs, compiles the served call with `torch.compile`, saves the output planes and times every configuration |
| `result.py` | Combines the rounds into the result and its checks |

## What is measured

Every configuration calls `moe_ep_prefill` the way the served prefill path does ([`engine/moe_kl.py`](https://github.com/uw-syfi/merlin/blob/305ac2a5529eae006a82f22d624bbcb1d8c5d7f21668a2aeff9a18eb0427648c/merlin/serving/ergo/neuron/engine/moe_kl.py#L172-L175)): dense BF16 output planes, `x_exact`, `fepi`, `dn_qb`, `pipe`, and `e4m1=2` when the weights are packed. The shapes are Ergo's (hidden 8192, expert width 4096, 256 experts, top-8, 4 local experts on the rank), the weights are random FP8 in merlin's kernel layout, and the work tables come from merlin's deterministic balanced table builder.

| Axis | Values (default: all) | Meaning |
|---|---|---|
| `WFMT` | `e4m1`, `e4m1-nopipe`, `fp8` | 6-bit E4M1 packed weights with the pipelined item loop (the served path), the same without `pipe`, and plain FP8 with `pipe` |
| `CASES` | `4096:real`, `4096:hot`, `4096:uniform`, `1024:real` | Rows in the chunk and routing: `real` is merlin's own skewed routing generator (`sim/kernel_bench.py`), on the rank holding the hottest expert; `hot` sends one slot of 44% of tokens to one local expert; `uniform` has no skew |

Each process compiles every configuration once, saves its output, runs 3 warm-up calls and then 30 timed calls, each completed by reading back one element, and keeps the median. `ab.sh` runs one process per commit per round, base then head, each with its own Neuron compile cache, for `ROUNDS` rounds (default 5); the result is the median of the per-round medians and their range. These are wall-clock times on one logical core and include the launch of each call; they compare two commits with each other, not with the device time a profiler reports.

## Prerequisites

- An EKS cluster with a Trainium2 node group that has the Neuron device plugin (`aws.amazon.com/neuron`) and the `aws.amazon.com/neuron` taint, for example the one [`architectures/amazon-eks`](../../architectures/amazon-eks/README.md) creates. One `trn2.3xlarge` is enough.
- Outbound access from the pod to `public.ecr.aws` and GitHub.
- On the machine that runs `run.sh`: Python 3, `git` and `kubectl` (see [examples/common](../../examples/common/README.md)).

## Run

```bash
export KUBE_CONTEXT=$(kubectl config current-context)
export RESULT_DIR=$HOME/awsome-aws-neuron-results
export MERLIN_BASE=305ac2a5529eae006a82f22d624bbcb1d8c5d7f21668a2aeff9a18eb0427648c
export MERLIN_HEAD_REPO=https://github.com/littlemex/merlin.git
export MERLIN_HEAD=perf/ergo-prefill-e4m1-relu2-scalare
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron
micro-benchmarks/merlin-ergo-moe-prefill/run.sh
```

`MERLIN_BASE` and `MERLIN_HEAD` are required: a commit, and a branch or commit, of merlin. `MERLIN_HEAD_REPO` names the repository `MERLIN_HEAD` is fetched from (default: merlin's own). `CASES` and `WFMT` take a comma-separated subset of the values above. The run takes about 15 minutes for all 12 configurations, most of it the image pull and the first compile. `run.sh` exits 0 only when the result passed.

## The result file

Besides the fields every example writes (see [examples/common](../../examples/common/README.md)), the result holds `merlin_base` and `merlin_head` (the full commits that ran), `kernel_file_sha256` of `moe_prefill_nki.py` at each, and per configuration `base_us`, `head_us`, their ranges over the rounds, `change_pct` and `bitwise_equal`. The checks:

| Check | Statement |
|---|---|
| `every_config_measured_every_round` | Every configuration has one median per round on both sides |
| `head_output_bitwise_equal_to_base` | For every configuration, head's output planes equal base's bit for bit |
| `head_changes_the_kernel_file` | `moe_prefill_nki.py` differs between the two commits, so the A/B is not of one kernel against itself |

`passed` needs every check. A head that is slower still passes: whether the change is worth it is read from `change_pct`, not from `passed`.

## Known limits

- One logical core of one chip, random weights and synthetic routing. The served prefill step also runs the all-gather, the work-table builder and the other layers; a kernel-level change has to be priced against that separately (merlin's `sim/replay.py`).
- `head_changes_the_kernel_file` only shows that the source changed. A change that is meant to alter the kernel but is shadowed inside it (for example by an existing local variable of the same name) compiles to the same kernel and shows up as a 0% change with equal outputs; give such a change a deliberately wrong variant once and check that `bitwise_equal` turns `false`.

## Verified environment

| Date | Neuron SDK | Image | Instance | Orchestrator | Upstream | Result | Verified in |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-26 | 2.33 (`neuronx-cc` 2.28.7631.0+8f7b0cf5) | `pytorch-inference-vllm-neuronx@sha256:b9a9015b…` (merlin's Ergo base image) | `trn2.3xlarge`, 1 node, Spot | EKS | merlin `305ac2a5529e` (base) vs `927f60f78621` (head) | 18 configurations (`CASES` with `256:real,64:real` added), head bitwise equal to base in all, served E4M1 `pipe` path -1.8 to -3.1%, all checks passed | commit `dffae92a` (`tree_clean: true`) |
