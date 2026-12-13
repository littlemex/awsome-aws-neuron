# GRPO with SkyRL on AWS Trainium

[SkyRL](https://github.com/NovaSky-AI/SkyRL) (Apache-2.0) is a modular RL library whose `skyrl_train` backend can use an external vLLM server and sync weights to it as checkpoint deltas through a shared directory, with no collective communication between the trainer and the server. This example runs SkyRL's GSM8K GRPO recipe on a single trn2.3xlarge: SkyRL's FSDP trainer on the native PyTorch `neuron` device in the Neuron PyTorch container, and SkyRL's standalone vLLM server on vLLM Neuron in the vLLM Neuron container. SkyRL is cloned at a pinned upstream commit and `patches/skyrl-neuron.patch` is applied on top of it.

| Container | Image | NeuronCores | Runs |
|---|---|---|---|
| `rollout` | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `skyrl.backends.skyrl_train.inference_servers.vllm_server_actor` |
| `trainer` | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `skyrl.train.entrypoints.main_base` (GRPO, FSDP) |

It is a smoke test: two training steps of two prompts with four samples each and 256 response tokens, with one delta weight sync into the server after every step.

| File | Purpose |
|---|---|
| `run.sh` | Creates the ConfigMap, starts the Job, waits for it and prints the per-step metrics |
| `setup.sh` | Clones SkyRL at `22151940`, applies the patch and installs SkyRL into the container, keeping the container's torch, vLLM and Ray |
| `patches/skyrl-neuron.patch` | The Neuron changes to SkyRL (see below) |
| `rollout.sh`, `trainer.sh` | The two containers' entry points |
| `prepare_gsm8k.py` | Builds a 4-prompt train split and a 2-prompt validation split with SkyRL's own GSM8K script ([openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT) |
| `kubernetes/grpo-skyrl-job.yaml` | The Job |

## What the patch changes

| Change | Files | Why |
|---|---|---|
| Allow `neuron` as a training device | `skyrl/backends/skyrl_train/utils/device.py` | SkyRL accepts only `cuda` and `xpu` |
| Keep the platform's own vLLM worker | `inference_servers/vllm_server_actor.py` | The standalone server sets the CUDA worker class whenever it is `auto` |
| vLLM 0.32 imports | `inference_servers/utils.py`, `render_server.py`, `vllm_server_actor.py` | vLLM Neuron ships vLLM 0.32, where the CLI argument classes live under `entrypoints.launchers` |
| A worker extension for delta sync | `inference_servers/neuron_worker_wrap.py` (new) | vLLM Neuron's worker has no weight-transfer API and loads a checkpoint once into a compiled model; the extension loads the synced checkpoint into a host-side copy and copies it into the live model |

The patch is a modification of SkyRL and stays under SkyRL's Apache-2.0 license. It is not yet proposed to SkyRL; the proposal is tracked in [#10](https://github.com/littlemex/awsome-aws-neuron/issues/10) and [#13](https://github.com/littlemex/awsome-aws-neuron/issues/13).

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it. Two free NeuronCores on one trn2 node are enough.
- Outbound internet access from the nodes, to clone SkyRL, install packages from PyPI and download [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) and GSM8K from Hugging Face.

## Run on Amazon EKS

```bash
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/training/grpo-skyrl
./run.sh --delete
```

Without `--delete`, `run.sh` leaves the Job and the ConfigMap in place for inspection. A run that worked prints the metrics of the two steps and ends with:

```text
[TRAINER] rollout server is up
'trainer/global_step': 2
'timing/sync_weights': '1.6...'
[TRAINER] exit 0
[OK] SkyRL GRPO finished
```

A reward of 0 is expected: 256 tokens are often too few for a complete GSM8K answer. The run shows that rollout, training and weight sync complete, not that the policy improves.

## Remove

```bash
kubectl delete job grpo-skyrl --ignore-not-found
kubectl delete configmap grpo-skyrl-scripts --ignore-not-found
```

## Known limits

- vLLM Neuron does not accept `NEURON_RT_VISIBLE_CORES` and always runs on the first NeuronCore of the device. `rollout.sh` records the core the device plugin gave the rollout container, and `trainer.sh` uses that core instead when the plugin gave the trainer core 0. If the plugin gives the pod neither core 0, the rollout still runs on core 0 and the trainer prints a warning; the run then fails only if another workload on the node uses core 0.
- vLLM Neuron rejects requests that ask for log probabilities, so the recipe sets `generator.sampling_params.logprobs=null` and turns evaluation off (`trainer.eval_interval=-1`), because the evaluation sampling parameters ask for them.
- SkyRL declares a Python range that excludes 3.14; `setup.sh` installs it with `--ignore-requires-python`. The trainer installs vLLM 0.33.0 without dependencies only for its config and weight-transfer types. It also installs `vllm-router`, because SkyRL's HTTP inference client imports it even when it talks to an external server.
- One trn2.3xlarge and one NeuronCore per side. Tensor parallelism, multi-node and trn2.48xlarge are not covered.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Images | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-13 | 2.34.0 | trn2.3xlarge, Capacity Block | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-…-sdk2.34.0`, `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-…-sdk2.34.0` | 2 steps, weight sync 1.60 s and 1.58 s | #17 |
