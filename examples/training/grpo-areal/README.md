# GRPO with AReaL on AWS Trainium

[AReaL](https://github.com/inclusionAI/AReaL) (Apache-2.0) is an asynchronous RL framework whose trainer talks to an external vLLM server over HTTP and hands it new weights through files on disk. This example runs AReaL's GSM8K GRPO recipe on a single trn2.3xlarge: AReaL's FSDP trainer on the native PyTorch `neuron` device in the Neuron PyTorch container, and AReaL's vLLM server on vLLM Neuron in the vLLM Neuron container. AReaL is cloned at a pinned upstream commit and `patches/areal-neuron.patch` is applied on top of it.

| Container | Image | NeuronCores | Runs |
|---|---|---|---|
| `rollout` | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `areal.engine.vllm_ext.areal_vllm_server` |
| `trainer` | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `PPOTrainer` (GRPO, FSDP) |

It is a smoke test: two training steps of two prompts with four samples each and 256 response tokens, with one weight update into the server after every step.

| File | Purpose |
|---|---|
| `run.sh` | Creates the ConfigMap, starts the Job, waits for it and prints the per-step metrics |
| `setup.sh` | Clones AReaL at `792554ff`, applies the patch and installs AReaL into the container, keeping the container's torch, vLLM and Ray |
| `patches/areal-neuron.patch` | The Neuron changes to AReaL (see below) |
| `rollout.sh`, `trainer.sh` | The two containers' entry points |
| `gsm8k_rlvr.py` | AReaL's GSM8K GRPO entry point with the GSM8K reward |
| `kubernetes/grpo-areal-job.yaml` | The Job |

## What the patch changes

| Change | Files | Why |
|---|---|---|
| A `neuron` platform | `areal/infra/platforms/neuron.py`, `__init__.py` | AReaL selects its device through a platform object; it has CUDA, NPU and CPU platforms only |
| vLLM 0.32 imports and pause API | `areal/engine/vllm_ext/areal_vllm_server.py` | vLLM Neuron ships vLLM 0.32, where the server helpers moved and `pause_generation` takes `mode` |
| Disk weight reload for vLLM Neuron | `areal/engine/vllm_ext/vllm_worker_extension.py` | vLLM Neuron loads a checkpoint once into a compiled model; the extension loads the new checkpoint into a host-side copy and copies it into the live model |
| No `torch.compile` for the log-prob helpers on Neuron | `areal/utils/functional/vocab_parallel.py` | The `neuron` device has no inductor backend |

The patch is a modification of AReaL and stays under AReaL's Apache-2.0 license. It is not yet proposed to AReaL; the proposal is tracked in [#12](https://github.com/littlemex/awsome-aws-neuron/issues/12) and [#11](https://github.com/littlemex/awsome-aws-neuron/issues/11).

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it. Two free NeuronCores on one trn2 node are enough.
- Outbound internet access from the nodes, to clone AReaL, install packages from PyPI and download [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) from Hugging Face.

## Run on Amazon EKS

```bash
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/training/grpo-areal
./run.sh --delete
```

`run.sh` takes about 20 minutes; most of it is package installation and the Neuron compilation on the first step. Without `--delete` it leaves the Job and the ConfigMap in place for inspection. A run that worked prints the two steps and ends with:

```text
[TRAINER] rollout server is up
Train step 1/3736 done.
ppo_actor/task_reward/avg                       │  3.7500e-01
timeperf/update_weights                                      │  2.7800e+00
Train step 2/3736 done.
ppo_actor/task_reward/avg                       │  5.0000e-01
timeperf/update_weights                                      │  2.6759e+00
[TRAINER] exit 0
[OK] AReaL GRPO finished
```

The step count reads 3736 because AReaL reports the steps of a full epoch; `total_train_steps=2` stops it after two. The run shows that rollout, training and the weight update complete, not that the policy improves.

## Remove

```bash
kubectl delete job grpo-areal --ignore-not-found
kubectl delete configmap grpo-areal-scripts --ignore-not-found
```

## Known limits

- vLLM Neuron does not accept `NEURON_RT_VISIBLE_CORES` and always runs on the first NeuronCore of the device. `rollout.sh` records the core the device plugin gave the rollout container, and `trainer.sh` uses that core instead when the plugin gave the trainer core 0. If the plugin gives the pod neither core 0, the rollout still runs on core 0 and the trainer prints a warning; the run then fails only if another workload on the node uses core 0.
- The weight update can be requested before the trainer has finished writing the checkpoint. The server then answers 400 ("No .safetensors files found") and AReaL's retry succeeds on a later attempt.
- AReaL declares Python below 3.13; the Neuron containers use Python 3.14, so `setup.sh` installs AReaL with `--ignore-requires-python`.
- One trn2.3xlarge and one NeuronCore per side. Tensor parallelism, multi-node and trn2.48xlarge are not covered.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Images | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-13 | 2.34.0 | trn2.3xlarge, Capacity Block | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-…-sdk2.34.0`, `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-…-sdk2.34.0` | 2 steps, weight update 2.78 s and 2.68 s | #17 |
