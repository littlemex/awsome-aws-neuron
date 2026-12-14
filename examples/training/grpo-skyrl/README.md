# GRPO with SkyRL on AWS Trainium

[SkyRL](https://github.com/NovaSky-AI/SkyRL) (Apache-2.0) is a modular RL library whose `skyrl_train` backend can use an external vLLM server and sync weights to it as checkpoint deltas through a shared directory, with no collective communication between the trainer and the server. This example runs SkyRL's GSM8K GRPO recipe on a single trn2.3xlarge: SkyRL's FSDP trainer on the native PyTorch `neuron` device in the Neuron PyTorch container, and SkyRL's standalone vLLM server on vLLM Neuron in the vLLM Neuron container. SkyRL is cloned at a pinned upstream commit and `patches/skyrl-neuron.patch` is applied on top of it.

| Container | Image | NeuronCores | Runs |
|---|---|---|---|
| `rollout` | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `skyrl.backends.skyrl_train.inference_servers.vllm_server_actor` |
| `trainer` | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `skyrl.train.entrypoints.main_base` (GRPO, FSDP) |

It is a smoke test: two training steps of two prompts with four samples each and 256 response tokens, with a delta weight sync into the server before training and after every step. Qwen3's thinking mode is off (`generator.chat_template_kwargs.enable_thinking=false`), so that the answers fit in 256 tokens and the GSM8K reward differs between samples.

| File | Purpose |
|---|---|
| `run.sh` | Runs the Job on the current `kubectl` context and writes the result file |
| `setup.sh` | Clones SkyRL at `22151940`, applies the patch and installs SkyRL into the container, keeping the container's torch, vLLM and Ray |
| `constraints-rollout.txt`, `constraints-trainer.txt` | The versions of every package `setup.sh` installs, from the verified run, used as pip constraints |
| `patches/skyrl-neuron.patch` | The Neuron changes to SkyRL (see below) |
| `rollout.sh`, `trainer.sh` | The two containers' entry points |
| `prepare_gsm8k.py` | Builds a 4-prompt train split and a 2-prompt validation split with SkyRL's own GSM8K script from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT) at a pinned revision |
| `skyrl_result.py` | Reads the trainer's and the rollout server's logs and writes the result file |
| `kubernetes/grpo-skyrl-job.yaml` | The Job |

## What the patch changes

| Change | Files | Why |
|---|---|---|
| Allow `neuron` as a training device | `skyrl/backends/skyrl_train/utils/device.py` | SkyRL accepts only `cuda` and `xpu` |
| Keep the platform's own vLLM worker | `inference_servers/vllm_server_actor.py` | The standalone server sets the CUDA worker class whenever it is `auto` |
| vLLM 0.32 imports | `inference_servers/utils.py`, `render_server.py`, `vllm_server_actor.py` | vLLM Neuron ships vLLM 0.32, where the CLI argument classes live under `entrypoints.launchers` |
| A worker extension for delta sync | `inference_servers/neuron_worker_wrap.py` (new) | vLLM Neuron's worker has no weight-transfer API and loads a checkpoint once into a compiled model; the extension loads the synced checkpoint into a host-side copy and copies every loaded tensor into the live model's storage, failing when one has no match or reads back different, and logs how many tensors of the served model changed |

The patch is a modification of SkyRL and stays under SkyRL's Apache-2.0 license. It is not yet proposed to SkyRL; the proposal is tracked in [#10](https://github.com/littlemex/awsome-aws-neuron/issues/10) and [#13](https://github.com/littlemex/awsome-aws-neuron/issues/13).

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- The node group advertises the `aws.amazon.com/neuroncore` resource (Neuron device plugin); each side requests one NeuronCore and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint. One trn2.3xlarge has four (logical NeuronCores, at the default of two physical cores each).
- The node's NeuronCore 0 is not used by another workload. In the vLLM Neuron image of this example, the server ran on the first NeuronCore of the device whatever `NEURON_RT_VISIBLE_CORES` said (see Known limits).
- Outbound internet access from the nodes, to clone SkyRL, install packages from PyPI and download [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) and [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT) from Hugging Face, both at pinned revisions.
- With no Trainium node (outside a Capacity Block window, or after a Spot interruption) the pod stays `Pending` and `run.sh` ends as not passed at its timeout; look at `kubectl describe pod -l job-name=grpo-skyrl`.

## Run on Amazon EKS

`run.sh` creates the ConfigMap with the scripts, applies the manifest on the current `kubectl` context, waits for the Job, and writes `grpo-skyrl-result.json` and the logs of every container to `$RESULT_DIR`. It exits 0 only when the run passed (see [`examples/common`](../../common/) for every field). `RESULT_DIR` defaults to `~/awsome-aws-neuron-results`; keep it outside the checkout, because `run.sh` refuses to run on uncommitted changes.

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/training/grpo-skyrl
./run.sh
```

A run takes about 25 minutes; most of it is package installation and the Neuron compilation of the first step. The result file ends with the example's checks:

```json
  ...
  "checks": {
    "device_is_neuron": true,
    "all_steps_ran": true,
    "gradient_finite": true,
    "gradient_nonzero_once": true,
    "engine_loaded_every_step": true,
    "engine_weights_changed": true,
    "scripts_match_checkout": true
  },
  ...
  "passed": true
```

| Check | What it shows |
|---|---|
| `device_is_neuron` | The trainer's device type is `neuron`; `setup.sh` stops before training otherwise |
| `all_steps_ran` | The trainer logged both steps |
| `gradient_finite` | Every step logged a finite gradient norm |
| `gradient_nonzero_once` | At least one step had a non-zero gradient norm. A step whose groups all got equal rewards has no advantage, so a zero in one step is correct |
| `engine_loaded_every_step` | The rollout engine copied weights into the model it serves at least as many times as there were steps, the same number of tensors each time. The copy fails, instead of skipping, when a loaded tensor has no tensor of the same name and shape in the served model, when an update loads a different set of tensors than the first one, or when a copied tensor reads back different |
| `engine_weights_changed` | At least one update changed the values of a tensor of the model the engine serves; the patch compares each tensor of the served model with the loaded one before copying it |
| `scripts_match_checkout` | The pod ran the files of the checkout |

In the verified run, the gradient norm was 2.68 and 2.43, the mean raw reward 0.25 and 0.125, and `timing/sync_weights` 14.06 s and 4.07 s. The engine logged 3 updates of 255 tensors each, one before training and one after each step, with 0, 192, 185 tensors of the served model changed: the first update carries the weights before any training step. The plugin gave the trainer core 2 and the rollout core 0.

The run shows that rollout, training and the weight update into the engine complete on Trainium, not that the policy improves.

## Remove

`run.sh` deletes the Job and the ConfigMap when it ends. With `KEEP=1 ./run.sh` it keeps them for inspection; remove them afterwards with:

```bash
kubectl delete job grpo-skyrl
kubectl delete configmap grpo-skyrl-scripts
```

## Known limits

- In the vLLM Neuron image of this example, the server ran on the first NeuronCore of the device whatever `NEURON_RT_VISIBLE_CORES` said. `rollout.sh` records the core the device plugin gave the rollout container, and `trainer.sh` uses that core instead when the plugin gave the trainer core 0. If the plugin gives the pod neither core 0, the rollout still runs on core 0, outside the pod's allocation, and the trainer prints a warning; the run then fails when another workload on the node uses core 0, which is why it is a prerequisite. The result file records, under `cores`, the cores the plugin gave each side, the ones each side ran on, and `rollout_core_in_allocation`; the verified runs took the branch shown there.
- In this example, vLLM Neuron failed the requests that asked for log probabilities (the error is raised in vLLM's `_create_completion_logprobs`), so the recipe sets `generator.sampling_params.logprobs=null` and turns evaluation off (`trainer.eval_interval=-1`), because the evaluation sampling parameters ask for them.
- SkyRL declares a Python range that excludes 3.14; `setup.sh` installs it with `--ignore-requires-python`. The trainer installs vLLM 0.33.0 without dependencies only for its config and weight-transfer types. It also installs `vllm-router`, because SkyRL's HTTP inference client imports it even when it talks to an external server.
- The trainer starts a single-node Ray cluster with `--num-gpus=1`, because SkyRL places its policy worker on a Ray `GPU` resource. The resource is only a placement token; the worker runs on the NeuronCore the container was given.
- The checks show that new weights were copied into the served model, not that the next generation used them; that comparison is tracked in #31.
- One trn2.3xlarge and one NeuronCore per side. Tensor parallelism, multi-node and trn2.48xlarge are not covered.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Containers | Upstream | Result | Verified in |
|---|---|---|---|---|---|---|---|
| 2026-12-14 | 2.34.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:5e6ce20def3e…`), `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:b348b5ff5df6…`) | SkyRL `2215194` | 2 steps, grad norm 2.68 and 2.43, 0, 192, 185 tensors changed in the served model, 13 minutes | #17 |
