# GRPO with miles on AWS Trainium

[miles](https://github.com/radixark/miles) (Apache-2.0) is an RL framework that separates the trainer from the rollout engine. Its Trainium support runs a [TorchTitan](https://github.com/pytorch/torchtitan) trainer on the native PyTorch `neuron` device ([TorchNeuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/frameworks/torch/index.html), in public beta) and an [SGLang](https://github.com/sgl-project/sglang) engine with the sglang-neuron plugin, and syncs the trainer's weights into the engine after every rollout. This example runs that whole loop on a single trn2.3xlarge, with miles' own Trainium launcher and Dockerfile used as published.

| Logical NeuronCores of the trn2.3xlarge | Used by |
|---|---|
| 0-1 | TorchTitan trainer, FSDP over 2 cores |
| 2-3 | sglang-neuron engine serving the policy, tensor parallel 2 |

It is a smoke test: two rollouts of two prompts with two samples each and 64 response tokens, one training step and one weight sync per rollout.

| File | Purpose |
|---|---|
| `run_qwen3_0p6b_trn2.py` | Sets the model ([Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache-2.0), the core split and a smoke recipe on top of miles' `scripts/trainium/torchtitan_launch.py`: it sets that module's `ENGINE_TP_SIZE` and adds a `smoke` entry to its `_RECIPES` at import, and changes no file of miles |
| `prepare_gsm8k.py` | Builds `{messages, label}` parquet files from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT), the layout miles' math reward reads |
| `digits_reward.py` | A smoke-test reward, the share of digit characters in the response, given to miles with `--custom-rm-path` |
| `miles_result.py` | Reads the trainer's log in the pod and writes the result of the run: rollouts, gradient norms and weight-sync times, with the checks |
| `run.sh` | Runs the Job with the image from `MILES_NEURON_IMAGE` on the current `kubectl` context and writes the result file |
| `kubernetes/grpo-miles-job.yaml` | A Job that prepares the model and data, starts the engine, waits for it to be healthy, and runs the trainer against it |

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- An Amazon ECR repository in the cluster's account and Region that the nodes can pull from, and a Linux x86_64 host with Docker and about 60 GB of free disk to build the image.
- The node group advertises the `aws.amazon.com/neuron` resource (Neuron device plugin); the Job requests one device and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint.
- The pod downloads the model and the dataset, so it needs outbound access to the Hugging Face Hub.
- With no Trainium node (outside a Capacity Block window, or after a Spot interruption) the pod stays `Pending` and `run.sh` ends as not passed at its timeout; look at `kubectl describe pod -l job-name=grpo-miles`.
- The container runtime gives containers an unlimited memlock limit, which the Neuron runtime needs to pin host memory. The Job checks the limit before anything else and stops when it is not unlimited; the container is not privileged. The verified node ran Amazon Linux 2023 with containerd 2.3, which gives one. The Job requests 10 CPUs and 110 GiB of memory, mounts a 32 GiB memory-backed `/dev/shm`, and uses up to 100 GiB of ephemeral storage. The verified trn2.3xlarge node had 11.9 CPUs, about 124 GiB of memory and about 179 GiB of ephemeral storage allocatable.

## Build the image

The image is built from miles' [`docker/Dockerfile.neuron`](https://github.com/radixark/miles/blob/daa739af0fe31a6f28aa5c503161f274d36e7d85/docker/Dockerfile.neuron) at a pinned commit. Its base is AWS's sglang-neuron container, which carries the Neuron SDK under the AWS Neuron software license; push the result to a private repository only.

```bash
export AWS_REGION=$(aws configure get region)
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

With the image from the build above, `run.sh` creates the ConfigMap with the launcher, starts the Job on the current `kubectl` context, waits for it, and writes `grpo-miles-result.json` and the full pod log to `$RESULT_DIR`. It exits 0 only when the run passed (see [`examples/common`](../../common/) for every field). `RESULT_DIR` defaults to `~/awsome-aws-neuron-results`; keep it outside the checkout, because `run.sh` refuses to run on uncommitted changes.

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
export AWS_REGION=$(aws configure get region)
export MILES_COMMIT=daa739af0fe31a6f28aa5c503161f274d36e7d85
export MILES_NEURON_IMAGE=$(aws sts get-caller-identity --query Account --output text).dkr.ecr.$AWS_REGION.amazonaws.com/miles-neuron:${MILES_COMMIT:0:8}
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/training/miles
./run.sh
```

The result file holds the rollout ids, the gradient norm of every step, the time of every weight sync from the trainer into the engine, and the checks `all_rollouts_ran`, `gradient_nonzero`, `weights_synced_every_rollout`, `reward_logged_every_rollout` and `scripts_match_checkout`, then `"passed": true`.

## Options

The Job wraps its settings in environment variables, which `run.sh` passes through when set, so the same Job runs a
learning run instead of the smoke test (Issue #37):

| Variable | Default | Meaning |
|---|---|---|
| `RECIPE` | `smoke` | `smoke` (two rollouts, 64 response tokens, `digits_reward.py`) or `full` (four samples of four prompts per rollout, 256 response tokens, miles' own `--rm-type math` reward graded against the `label` column `prepare_gsm8k.py` writes) |
| `NUM_ROLLOUT` | 2 | Rollouts of the active recipe |
| `LR` | `1e-6` | Learning rate |
| `EVAL_N` | 0 | GSM8K test rows `gsm8k_eval.py` grades greedily against the sglang-neuron engine before `train` starts and again after it finishes, while the engine is still serving; 0 skips both. Comparing the two files' `fixed_prompt_response` (the first row, generated greedily) also shows whether the engine's served weights changed after a sync (Issue #26) |
| `EVAL_MAX_NEW` | 256 | Generation length for the evaluation |

```bash
RECIPE=full NUM_ROLLOUT=20 LR=3e-6 EVAL_N=100 ./run.sh
```

The engine compiles its graphs before it reports healthy, and the trainer compiles on its first step, so most of a 30-minute smoke run is compilation. The pod log ends with the rollout metrics, the time of each weight sync, and the last line. Example output; the numbers differ from run to run:

```text
rollout 1: {'rollout/response_lengths': 64.0, 'rollout/rewards': -2.384185791015625e-07, 'rollout/truncated': 1.0, ...
update_weights_time': 1.9337739944458008
[DONE] miles GRPO finished 2 rollouts
```

The launcher replaces miles' GSM8K reward with `digits_reward.py`. At 64 tokens a 0.6B model almost never writes a boxed answer, so the GSM8K reward is 0 for every sample, the group-relative advantage is 0, and the policy gradient is exactly 0 (`train/grad_norm` 0.0). The share of digit characters differs between the samples of a group, so the gradient is not zero and the weights move. The `raw_rewards` field of the result file is `rollout/raw_reward`, the reward before miles normalizes it within each group; `rollout/rewards` in the log is the normalized reward, so it averages to about 0. The run shows that rollout, training and weight sync complete, not that the policy improves.

## Remove

`run.sh` deletes the Job and the ConfigMap when it ends. With `KEEP=1 ./run.sh` it keeps them for inspection; remove them afterwards with:

```bash
kubectl delete job grpo-miles
kubectl delete configmap grpo-miles-launch
```

## Known limits

- miles' Dockerfile at this commit builds on [`pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04`](https://github.com/radixark/miles/blob/daa739af0fe31a6f28aa5c503161f274d36e7d85/docker/Dockerfile.neuron#L8), so this example runs on 2.33 while the other examples in this directory run on 2.34.
- miles' Trainium path patches sglang-neuron's weight sync at build time with a patch that ships in the miles repository; this example does not add or change any patch.
- The Dockerfile clones the trainer's own sglang checkout (`sgl-project/sglang`, branch `sglang-miles`) into `/opt/sglang-miles` and only adds it to `PYTHONPATH`; it never installs that checkout's own dependencies, which at this commit includes `meteorjson` (imported by `sglang/srt/arg_groups/arg_utils.py`, hit as soon as `train.py` parses its arguments). `pip install --quiet meteorjson` before `train` runs installs the one package this needed; built either with `docker build` or with BuildKit, the image is missing the same package the same way, since both build the same Dockerfile.
- One trn2.3xlarge: the trainer and the engine share one device, two logical cores each. Multi-node and trn2.48xlarge are not covered.
- The image is referenced by the tag you build; the digest that ran is recorded under `images` in the result file.
- The `full` recipe's accuracy and `engine_weights_changed` check come from `gsm8k_eval.py` calling the sglang-neuron engine directly; they do not record the trainer's or the engine's device, since both run inside one pod that holds the whole Neuron device by construction (`resources.limits.aws.amazon.com/neuron: 1`), on the logical cores `NEURON_RT_VISIBLE_CORES` names for each (`0-1` trainer, `2-3` engine).
- `gradient_nonzero` can fail on a real learning run without anything being wrong: GRPO's advantage is the reward normalized within its own group, so a step whose group of rollouts all got the same reward has zero advantage and an exactly-zero gradient by construction (6 of 60 steps, in the run above). `passed` stays strict about this rather than special-casing it, so a result with this one check false and every other check true is a normal GRPO run, not a broken one.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Image | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-14 | 2.33.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | miles `daa739af`, `docker/Dockerfile.neuron` (`sha256:d3fe6dde4cf4…`) | 2 rollouts, grad norm 12.23 and 11.39, weight sync 20.90 s on the first and 1.93 s on the second, 29 minutes | #3 |
| 2026-12-14 | 2.33.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | miles `daa739af`, `docker/Dockerfile.neuron` (`sha256:d3fe6dde4cf4…`) | 2 rollouts, not privileged, grad norm 12.38 and 13.02, weight sync 21.07 s on the first and 1.96 s on the second, 30 minutes | #17 |
| 2026-12-23 | 2.33.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | miles `daa739af`, built with the README's `docker build` command as written (`sha256:4bfdcccbf7a9…`), plus `pip install meteorjson` in the Job (#28) | 2 rollouts, grad norm 11.60 and 11.63, weight sync 20.87 s on the first and 2.07 s on the second, 36 minutes | #28 |
| 2026-12-23 | 2.33.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | miles `daa739af`, same image as above | `RECIPE=full NUM_ROLLOUT=60 LR=3e-6 EVAL_N=100 ./run.sh`: 60 rollouts, GSM8K accuracy 54/100 before training to 58/100 after (greedy, via the engine's own `/generate`), the fixed-prompt response changed after every weight sync (`engine_weights_changed`), 45 minutes | #26, #37 |
