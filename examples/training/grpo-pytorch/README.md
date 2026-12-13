# GRPO in plain PyTorch on AWS Trainium

A minimal Group Relative Policy Optimization (GRPO) loop with no RL library and no serving engine: generation is `transformers` `generate`, training is a backward pass and an AdamW step, and both run on the native PyTorch `neuron` device of the Neuron SDK. It shows the two halves of an RL step on Trainium with nothing in between, and is the baseline the library examples next to it can be compared with.

It is a smoke test, not a training recipe: the defaults run two steps, four completions of 32 tokens for one prompt, and are not tuned for speed or reward.

| File | Purpose |
|---|---|
| `grpo_pytorch.py` | The GRPO loop: sample a group per prompt, score it, normalize the rewards within the group into advantages, and take one policy-gradient step |
| `prepare_gsm8k.py` | Builds `{messages, label}` parquet files from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT) |
| `requirements.txt` | Python packages installed on top of the Neuron PyTorch container, pinned |
| `kubernetes/grpo-pytorch-job.yaml` | A Job that installs the packages, prepares the data, downloads [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) at a pinned revision, and runs the loop |

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- Optional: [`observability/neuron-observer`](../../../observability/neuron-observer/) for the RL dashboard described below.

## Run on Amazon EKS

Create the ConfigMap with the scripts, then start the Job:

```bash
kubectl create configmap grpo-pytorch-scripts \
  --from-file=grpo_pytorch.py --from-file=prepare_gsm8k.py --from-file=requirements.txt
kubectl apply -f kubernetes/grpo-pytorch-job.yaml
kubectl wait --for=condition=complete job/grpo-pytorch --timeout=60m
kubectl logs job/grpo-pytorch | grep -E '^\[(step|DONE)'
```

The log shows one line per step and a final line:

```text
[step 0] reward_mean=0.131 loss=-0.07970 grad_norm=42.7500 max_param_change=1.907e-06 gen=723.2s train=74.0s sample='...'
[step 1] reward_mean=0.032 loss=-0.05997 grad_norm=21.6250 max_param_change=1.907e-06 gen=32.9s train=27.8s sample='...'
[DONE] native GRPO ran generate + backward + optimizer step on device neuron
```

Step 0 compiles every graph the step needs, which takes about 12 minutes on a trn2.3xlarge; step 1 reuses them and generates in 33 seconds. `grad_norm` and `max_param_change` show that the gradient reached the weights. The Job uses `--reward digits`, a smoke-test reward (the share of digit characters in a completion) that differs between the samples of a group from the first tokens, so the advantage is not zero; `--reward gsm8k` scores the boxed answer against the label instead, which is almost always 0 at 32 tokens.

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

## Watch the run in Grafana

With the monitoring of [`observability/neuron-observer`](../../../observability/neuron-observer/) installed, point the Job at its Pushgateway and open the "RL (GRPO) on Trainium" dashboard, which shows the step metrics above NeuronCore utilization and device memory:

```bash
kubectl set env --local -f kubernetes/grpo-pytorch-job.yaml \
  RL_PUSHGATEWAY_URL=http://pushgateway.in-cluster-monitoring.svc:9091 -o yaml | kubectl apply -f -
```

The Pushgateway keeps a group until it is deleted; see the upstream monitoring README for `push.py delete`.

## Remove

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
| 2026-12-12 | 2.34.0 | trn2.3xlarge, 1 device, Spot | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` | 2 steps, grad norm 42.75 and 21.63, weights updated | #3 |
| 2026-12-12 | 2.34.0 | trn2.3xlarge, 1 device, Capacity Block | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` | 2 steps, grad norm 31.25 and 19.75, weights updated | #3 |
