# GRPO with verl on AWS Trainium

[verl](https://github.com/verl-project/verl) (Apache-2.0) is an RL framework built on Ray with a registry for hardware platforms, rollout engines and weight-sync backends. This example runs verl's separate-async GRPO trainer on a single trn2.3xlarge as a two-node Ray cluster: the FSDP2 actor on the native PyTorch `neuron` device in a pod with the Neuron PyTorch image, and verl's vLLM server on vLLM Neuron in a pod with the vLLM Neuron image. The two images carry different torch versions, so the trainer and the rollout cannot share a process; weights move between them through Ray's object store. verl is cloned at a pinned upstream commit and `patches/verl-neuron.patch` is applied on top of it.

| Pod | Image | NeuronCores | Ray node resources | Runs |
|---|---|---|---|---|
| `grpo-verl-trainer` | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `NEURON`, `trainer_node` | `verl.trainer.main_ppo`, FSDP2 actor |
| `grpo-verl-rollout` | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `NEURON`, `rollout_node`, `rollout_core_<n>` (head) | verl's vLLM HTTP server |

It is a smoke test: two training steps of two prompts with four samples each and 256 response tokens, with a weight update into the server after the steps.

| File | Purpose |
|---|---|
| `run.sh` | Creates the ConfigMap, starts the Service and the two Jobs, waits for the trainer and prints the per-step metrics |
| `setup.sh` | Clones verl at `bb7ae42a`, applies the patch, installs verl into the container keeping the container's torch, vLLM and Ray, builds the GSM8K data with verl's own script, and downloads the model. Both pods build the data because Ray may place verl's data loader on either of them |
| `patches/verl-neuron.patch` | The Neuron changes to verl (see below) |
| `trainer.sh`, `rollout.sh` | The two pods' entry points |
| `launch.py` | Starts `verl.trainer.main_ppo` with a Python 3.14 workaround for Hydra 1.3's argparse use |
| `kubernetes/grpo-verl.yaml` | The headless Service for the Ray head and the two Jobs |

## What the patch changes

All but one change are additions through verl's own registries.

| Change | Files | Registry | Why |
|---|---|---|---|
| A Neuron platform (`VERL_PLATFORM=aws`) | `verl/plugin/platform/platform_neuron.py`, `platform_manager.py` | `PlatformRegistry` | verl selects device, communication backend and Ray resource through the platform. Ray's built-in `neuron_cores` refuses fractional requests, so the platform uses a custom resource `NEURON` |
| `neuron` as an FSDP device | `verl/workers/engine/fsdp/transformer_impl.py` | `EngineRegistry` | Each engine lists the devices it supports |
| A host-memory weight-sync backend (`ray_host`) | `verl/checkpoint_engine/ray_host_checkpoint_engine.py`, `__init__.py` | `CheckpointEngineRegistry` | verl's built-in backends need a collective library or CUDA IPC shared by both sides |
| A vLLM Neuron worker extension | `verl/workers/rollout/vllm/utils/neuron_worker_extension.py` | `worker_extension_cls` setting | vLLM Neuron loads a checkpoint once into a compiled model; the extension loads the received weights into a host-side copy and copies them into the live model |
| Pin a resource pool to a node (`VERL_POOL_NODE_RESOURCES`) | `verl/single_controller/ray/base.py` | none (15 lines in the core) | Without it the trainer pool can be placed on the rollout node |

The patch is a modification of verl and stays under verl's Apache-2.0 license. It is not yet proposed to verl; the proposal is tracked in [#16](https://github.com/littlemex/awsome-aws-neuron/issues/16), with [#14](https://github.com/littlemex/awsome-aws-neuron/issues/14) and [#15](https://github.com/littlemex/awsome-aws-neuron/issues/15) for the Python 3.14 issues.

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it. Two free NeuronCores are enough; the two pods can land on the same trn2 node.
- Outbound internet access from the nodes, to clone verl, install packages from PyPI and download [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) and [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT) from Hugging Face.

## Run on Amazon EKS

```bash
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/training/grpo-verl
./run.sh --delete
```

Without `--delete`, `run.sh` leaves the Jobs, the Service and the ConfigMap in place for inspection. A run that worked prints the metrics of the two steps and ends with:

```text
[TRAINER] NeuronCore 1, rollout on core 0
step:1 
timing_s/update_weights:8.30...
step:2 
timing_s/update_weights:7.79...
[TRAINER] exit 0
[OK] verl GRPO finished
```

A score of 0 is expected: 256 tokens are often too few for a complete GSM8K answer. The run shows that rollout, training and weight sync complete, not that the policy improves.

## Remove

```bash
kubectl delete -f kubernetes/grpo-verl.yaml --ignore-not-found
kubectl delete configmap grpo-verl-scripts --ignore-not-found
```

## Known limits

- vLLM Neuron does not accept `NEURON_RT_VISIBLE_CORES` and always runs on the first NeuronCore of the device, while the device plugin may give core 0 to the trainer pod. The rollout pod publishes the core it was given as the Ray resource `rollout_core_<n>`, and a trainer pod given core 0 takes core `<n>` instead. When neither pod was given core 0, `trainer.sh` prints a warning; the run then fails only if another workload on the node uses core 0.
- vLLM Neuron rejects eager mode and requests for log probabilities, so the recipe sets `enforce_eager=False` and `calculate_log_probs=False`, and turns off prefix caching, chunked prefill and sleep mode.
- verl's dataloader workers lose the dataset on Python 3.14, so the recipe sets `data.dataloader_num_workers=0` ([#14](https://github.com/littlemex/awsome-aws-neuron/issues/14)).
- verl's platform is process-wide, so both pods use the Neuron platform. A trainer on one accelerator family and a rollout on another is not covered.
- One NeuronCore per side. Tensor parallelism, multi-node and trn2.48xlarge are not covered.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Images | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-13 | 2.34.0 | trn2.3xlarge, Capacity Block | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-…-sdk2.34.0`, `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-…-sdk2.34.0` | 2 steps, weight update 8.31 s and 7.79 s | #17 |
