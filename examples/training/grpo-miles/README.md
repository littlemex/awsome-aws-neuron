# GRPO with miles on AWS Trainium

[miles](https://github.com/radixark/miles) (Apache-2.0) is an RL framework that separates the trainer from the rollout engine. Its Trainium support runs a [TorchTitan](https://github.com/pytorch/torchtitan) trainer on the native PyTorch `neuron` device and an [SGLang](https://github.com/sgl-project/sglang) engine with the sglang-neuron plugin, and syncs the trainer's weights into the engine after every rollout. This example runs that whole loop on a single trn2.3xlarge, with miles' own Trainium launcher and Dockerfile used as published.

| Logical NeuronCores of the trn2.3xlarge | Used by |
|---|---|
| 0-1 | TorchTitan trainer, FSDP over 2 cores |
| 2-3 | sglang-neuron engine serving the policy, tensor parallel 2 |

It is a smoke test: two rollouts of two prompts with two samples each and 64 response tokens, one training step and one weight sync per rollout.

| File | Purpose |
|---|---|
| `run_qwen3_0p6b_trn2.py` | Sets the model ([Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache-2.0), the core split and a smoke recipe on top of miles' `scripts/trainium/torchtitan_launch.py`, which it imports unchanged |
| `prepare_gsm8k.py` | Builds `{messages, label}` parquet files from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT), the layout miles' math reward reads |
| `kubernetes/grpo-miles-job.yaml` | A Job that prepares the model and data, starts the engine, waits for it to be healthy, and runs the trainer against it |

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- An Amazon ECR repository in the cluster's account and Region that the nodes can pull from, and a Linux x86_64 host with Docker and about 60 GB of free disk to build the image.

## Build the image

The image is built from miles' [`docker/Dockerfile.neuron`](https://github.com/radixark/miles/blob/daa739af0fe31a6f28aa5c503161f274d36e7d85/docker/Dockerfile.neuron) at a pinned commit. Its base is AWS's sglang-neuron container, which carries the Neuron SDK under the AWS Neuron software license; push the result to a private repository only.

```bash
export AWS_REGION=ap-southeast-4
export MILES_COMMIT=daa739af0fe31a6f28aa5c503161f274d36e7d85
export ECR_REPO=$(aws sts get-caller-identity --query Account --output text).dkr.ecr.$AWS_REGION.amazonaws.com/miles-neuron
aws ecr create-repository --repository-name miles-neuron --region "$AWS_REGION" --image-scanning-configuration scanOnPush=true
aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "${ECR_REPO%%/*}"
docker build -t "$ECR_REPO:${MILES_COMMIT:0:8}" -f docker/Dockerfile.neuron \
  --build-arg MILES_COMMIT="$MILES_COMMIT" "https://github.com/radixark/miles.git#$MILES_COMMIT"
docker push "$ECR_REPO:${MILES_COMMIT:0:8}"
```

The image is about 13 GB.

## Run on Amazon EKS

```bash
kubectl create configmap grpo-miles-launch --from-file=run_qwen3_0p6b_trn2.py --from-file=prepare_gsm8k.py
sed "s#MILES_NEURON_IMAGE#$ECR_REPO:${MILES_COMMIT:0:8}#" kubernetes/grpo-miles-job.yaml | kubectl apply -f -
kubectl wait --for=condition=complete job/grpo-miles --timeout=90m
kubectl logs job/grpo-miles | grep -oE '^\[(OK|DONE|ERROR)\].*|rollout [0-9]+: .{0,120}|update_weights_time.{0,24}'
```

The engine compiles its graphs before it reports healthy, and the trainer compiles on its first step, so most of a 30-minute smoke run is compilation. A run that worked ends with the rollout metrics, the time of each weight sync from the trainer into the engine, and the last line:

```text
rollout 1: {'rollout/response_lengths': 64.0, 'rollout/rewards': 0.0, 'rollout/truncated': 1.0, ...
update_weights_time': 1.552328109741211
[DONE] miles GRPO finished 2 rollouts
```

A reward of 0 is expected: 64 tokens are too few for a boxed answer. The run shows that rollout, training and weight sync complete, not that the policy improves.

## Remove

```bash
kubectl delete job grpo-miles
kubectl delete configmap grpo-miles-launch
```

## Known limits

- The sglang-neuron container exists for Neuron SDK 2.33.0 only, so this example runs on 2.33 while the other examples in this directory run on 2.34.
- miles' Trainium path patches sglang-neuron's weight sync at build time with a patch that ships in the miles repository; this example does not add or change any patch.
- One trn2.3xlarge: the trainer and the engine share one device, two logical cores each. Multi-node and trn2.48xlarge are not covered.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Image | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-12 | 2.33.0 | trn2.3xlarge, 1 device, Spot | Amazon EKS 1.36 | miles `daa739af`, `docker/Dockerfile.neuron` | 2 rollouts, weight sync 1.55 s | #3 |
| 2026-12-12 | 2.33.0 | trn2.3xlarge, 1 device, Capacity Block | Amazon EKS 1.36 | miles `daa739af`, `docker/Dockerfile.neuron` | 2 rollouts, weight sync 20.87 s on the first and 1.50 s on the second | #3 |
