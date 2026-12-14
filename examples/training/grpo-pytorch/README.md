# GRPO in plain PyTorch on AWS Trainium

A minimal Group Relative Policy Optimization (GRPO) loop with no RL library and no serving engine: generation is `transformers` `generate`, training is a backward pass and an AdamW step, and both run on the native PyTorch `neuron` device of the Neuron SDK ([TorchNeuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/frameworks/torch/index.html), in public beta in Neuron SDK 2.34). It shows the two halves of an RL step on Trainium with nothing in between, and is the baseline the library examples next to it can be compared with.

It is a smoke test, not a training recipe: the Job runs two steps of four completions of 32 tokens for one prompt, and nothing is tuned for speed or reward.

| File | Purpose |
|---|---|
| `grpo_pytorch.py` | The GRPO loop: sample a group per prompt, score it, normalize the rewards within the group into advantages, and take one policy-gradient step |
| `prepare_gsm8k.py` | Builds `{messages, label}` parquet files from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT) |
| `requirements.txt` | Python packages installed on top of the Neuron PyTorch container, pinned |
| `run.sh` | Runs the Job on the current `kubectl` context and writes the result file |
| `kubernetes/grpo-pytorch-job.yaml` | A Job that installs the packages, prepares the data, downloads [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) at a pinned revision, and runs the loop |

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- The node group advertises the `aws.amazon.com/neuron` resource (Neuron device plugin); the Job requests one device and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint.
- The pod downloads packages, the model and the dataset, so it needs outbound access to PyPI and the Hugging Face Hub.
- With no Trainium node (outside a Capacity Block window, or after a Spot interruption) the pod stays `Pending` and `run.sh` ends as not passed at its timeout; look at `kubectl describe pod -l job-name=grpo-pytorch`.
- Optional: [`observability/neuron-observer`](../../../observability/neuron-observer/) for the RL dashboard described below.

## Run on Amazon EKS

`run.sh` creates the ConfigMap with the scripts, starts the Job on the current `kubectl` context, waits for it, and writes `grpo-pytorch-result.json` and the full pod log to `$RESULT_DIR`. It exits 0 only when the run passed (see [`examples/common`](../../common/) for every field). `RESULT_DIR` defaults to `~/awsome-aws-neuron-results`; keep it outside the checkout, because `run.sh` refuses to run on uncommitted changes.

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/training/grpo-pytorch
./run.sh
```

The result file ends with the example's checks:

```json
  "device": "neuron:0",
  ...
  "checks": {
    "device_is_neuron": true,
    "all_steps_ran": true,
    "gradient_nonzero": true,
    "weights_moved": true,
    "scripts_match_checkout": true
  },
  ...
  "passed": true
```

The pod log shows one line per step. Example output; the numbers differ from run to run:

```text
[step 0] reward_mean=0.115 loss=-0.14809 grad_norm=55.0000 max_param_change=1.907e-06 gen=709.8s train=71.8s sample='...'
[step 1] reward_mean=0.042 loss=0.06055 grad_norm=20.6250 max_param_change=1.907e-06 gen=32.0s train=27.6s sample='...'
[DONE] native GRPO ran generate + backward + optimizer step on device neuron
```

Step 0 compiles every graph the step needs, which takes about 12 minutes on a trn2.3xlarge; step 1 reuses them and generates in 32 seconds. `grad_norm` and `max_param_change` show that the gradient reached the weights. The Job uses `--reward digits`, a smoke-test reward (the share of digit characters in a completion) that differs between the samples of a group from the first tokens, so the advantage is not zero; `--reward gsm8k` scores the boxed answer against the label instead, which is almost always 0 at 32 tokens.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--steps` | 1 | GRPO steps |
| `--prompts` | 1 | Prompts per step |
| `--group` | 2 | Completions per prompt; the Job uses 4 |
| `--max-new-tokens` | 32 | Completion length |
| `--reward` | `gsm8k` | `gsm8k` (boxed answer equals the label) or `digits` (smoke test) |
| `--push-url` | `$RL_PUSHGATEWAY_URL` | Pushgateway base URL; when set, each step is pushed as `rl_*` gauges |
| `--run` | `$RL_RUN` or `grpo-pytorch` | Value of the `run` label of the pushed metrics |
| `--result-file` | `$RL_RESULT_FILE` | When set, the device, the per-step metrics and the checks are written there as JSON; the Job sets it |

## Watch the run in Grafana

With the monitoring of [`observability/neuron-observer`](../../../observability/neuron-observer/) installed, point the Job at its Pushgateway and open the "RL (GRPO) on Trainium" dashboard, which shows the step metrics above NeuronCore utilization and device memory:

```bash
RL_PUSHGATEWAY_URL=http://pushgateway.in-cluster-monitoring.svc:9091 ./run.sh
```

The Pushgateway keeps a group until it is deleted; see the upstream monitoring README for `push.py delete`.

## Remove

`run.sh` deletes the Job and the ConfigMap when it ends. With `KEEP=1 ./run.sh` it keeps them for inspection; remove them afterwards with:

```bash
kubectl delete job grpo-pytorch
kubectl delete configmap grpo-pytorch-scripts
```

## Known limits

- The first step's compilation dominates a short run. The compiled graphs are kept in the container's Neuron cache and are lost with the pod.
- `transformers` `generate` runs the decode loop in eager mode one token at a time; it is a correctness baseline, not a fast rollout.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Container | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-14 | 2.34.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:b348b5ff5df6…`) | 2 steps, grad norm 55.0 and 20.63, weights updated, 15 minutes | #3 |
| 2026-12-14 | 2.34.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:b348b5ff5df6…`) | 2 steps, grad norm 41.5 and 18.25, weights updated, 15 minutes, pinned inputs | #17 |
