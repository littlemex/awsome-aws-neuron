# GRPO with AReaL on AWS Trainium

[AReaL](https://github.com/inclusionAI/AReaL) (Apache-2.0) is an asynchronous RL framework whose trainer talks to an external vLLM server over HTTP and hands it new weights through files on disk. This example runs AReaL's GSM8K GRPO recipe on a single trn2.3xlarge: AReaL's FSDP trainer on the native PyTorch `neuron` device in the Neuron PyTorch container, and AReaL's vLLM server on vLLM Neuron in the vLLM Neuron container. AReaL is cloned at a pinned upstream commit and `patches/areal-neuron.patch` is applied on top of it.

| Container | Image | NeuronCores | Runs |
|---|---|---|---|
| `rollout` | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `areal.engine.vllm_ext.areal_vllm_server` |
| `trainer` | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `PPOTrainer` (GRPO, FSDP) |

It is a smoke test: two training steps of two prompts with four samples each and 256 response tokens, with one weight update into the server after every step. Qwen3's thinking mode is off, as in AReaL's recipe, so that the answers fit in 256 tokens and the GSM8K reward differs between samples.

| File | Purpose |
|---|---|
| `run.sh` | Runs the Job on the current `kubectl` context and writes the result file |
| `setup.sh` | Clones AReaL at `792554ff`, applies the patch and installs AReaL into the container, keeping the container's torch, vLLM and Ray |
| `constraints-rollout.txt`, `constraints-trainer.txt` | The versions of every package `setup.sh` installs, from the verified run, used as pip constraints |
| `patches/areal-neuron.patch` | The Neuron changes to AReaL (see below) |
| `rollout.sh`, `trainer.sh` | The two containers' entry points |
| `gsm8k_rlvr.py` | A GSM8K GRPO entry point written for this example on AReaL's `PPOTrainer` and RLVR workflow with the GSM8K reward, with Qwen3's thinking off and [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT) at a pinned revision |
| `areal_result.py` | Reads the trainer's and the rollout server's logs and writes the result file |
| `kubernetes/grpo-areal-job.yaml` | The Job |

## What the patch changes

| Change | Files | Why |
|---|---|---|
| A `neuron` platform | `areal/infra/platforms/neuron.py`, `__init__.py` | AReaL selects its device through a platform object and has no Neuron platform |
| vLLM 0.32 imports and pause API | `areal/engine/vllm_ext/areal_vllm_server.py` | The vLLM Neuron image of this example ships vLLM 0.32, which has the server helpers under `entrypoints.launchers` and `entrypoints.serve`, `pause_generation` takes `mode`, and the app is built in `launchers.api_server.entry`, so AReaL's `build_app` is installed there too |
| `AREAL_VLLM_PAUSE_CLEAR_CACHE=0` turns off the cache resets on pause | `areal/engine/vllm_ext/areal_vllm_server.py` | vLLM Neuron's worker does not implement them; `rollout.sh` sets it |
| No barrier in `sync()` with one worker | `areal/engine/vllm_ext/vllm_worker_extension.py` | A single worker has nothing to wait for, and the barrier failed on vLLM Neuron in this example. It changes the behaviour on every platform only when there is one worker |
| Disk weight reload for vLLM Neuron | `areal/engine/vllm_ext/vllm_worker_extension.py` | vLLM Neuron loads a checkpoint once into a compiled model; the extension loads the new checkpoint into a host-side copy and copies every loaded tensor into the live model's storage, failing when one has no match or reads back different, and logs how many tensors of the served model changed |
| No `torch.compile` for the log-prob helpers on Neuron | `areal/utils/functional/vocab_parallel.py` | The `neuron` device has no inductor backend |

The patch is a modification of AReaL and stays under AReaL's Apache-2.0 license. It is not yet proposed to AReaL; the proposal is tracked in [#12](https://github.com/littlemex/awsome-aws-neuron/issues/12) and [#11](https://github.com/littlemex/awsome-aws-neuron/issues/11).

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- The node group advertises the `aws.amazon.com/neuroncore` resource (Neuron device plugin); each side requests one NeuronCore and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint. One trn2.3xlarge has four (logical NeuronCores, at the default of two physical cores each).
- The node's NeuronCore 0 is not used by another workload. In the vLLM Neuron image of this example, the server ran on the first NeuronCore of the device whatever `NEURON_RT_VISIBLE_CORES` said (see Known limits).
- Outbound internet access from the nodes, to clone AReaL, install packages from PyPI and download [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) and [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT) from Hugging Face, both at pinned revisions.
- With no Trainium node (outside a Capacity Block window, or after a Spot interruption) the pod stays `Pending` and `run.sh` ends as not passed at its timeout; look at `kubectl describe pod -l job-name=grpo-areal`.

## Run on Amazon EKS

`run.sh` creates the ConfigMap with the scripts, applies the manifest on the current `kubectl` context, waits for the Job, and writes `grpo-areal-result.json` and the logs of every container to `$RESULT_DIR`. It exits 0 only when the run passed (see [`examples/common`](../../common/) for every field). `RESULT_DIR` defaults to `~/awsome-aws-neuron-results`; keep it outside the checkout, because `run.sh` refuses to run on uncommitted changes.

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/training/grpo-areal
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

In the verified run, AReaL logged `Train step 1/3736 done` and `Train step 2/3736 done`: 3736 is the number of steps in one epoch of GSM8K, and `+total_train_steps=2` stops the run after two. The gradient norm was 6.6688 and 0.0, the mean reward 0.375 and 0.5, and `timeperf/update_weights` 4.59 s and 3.78 s. The engine logged 2 updates of 255 tensors each, with 0, 194 tensors of the served model changed. The learning rate of the first step is 0 (`update/lr` 0.0, the warmup of `gsm8k_grpo_cpu.yaml`), so the first update leaves every tensor as it was; the second step has a learning rate of 5.67e-6 and changes 194. Its gradient norm is 0 because both of its groups got equal rewards, and the weights still move with the optimizer state of the first step. The plugin gave the trainer core 1 and the rollout core 0.

The run shows that rollout, training and the weight update into the engine complete on Trainium, not that the policy improves.

## Remove

`run.sh` deletes the Job and the ConfigMap when it ends. With `KEEP=1 ./run.sh` it keeps them for inspection; remove them afterwards with:

```bash
kubectl delete job grpo-areal
kubectl delete configmap grpo-areal-scripts
```

## Known limits

- In the vLLM Neuron image of this example, the server ran on the first NeuronCore of the device whatever `NEURON_RT_VISIBLE_CORES` said. `rollout.sh` records the core the device plugin gave the rollout container, and `trainer.sh` uses that core instead when the plugin gave the trainer core 0. If the plugin gives the pod neither core 0, the rollout still runs on core 0, outside the pod's allocation, and the trainer prints a warning; the run then fails when another workload on the node uses core 0, which is why it is a prerequisite. The result file records, under `cores`, the cores the plugin gave each side, the ones each side ran on, and `rollout_core_in_allocation`; the verified runs took the branch shown there.
- The weight update can be requested before the trainer has finished writing the checkpoint. The server then answers 400 ("No .safetensors files found") and AReaL's retry succeeds on a later attempt.
- AReaL declares Python below 3.13; the Neuron containers use Python 3.14, so `setup.sh` installs AReaL with `--ignore-requires-python`.
- The recipe file is AReaL's `gsm8k_grpo_cpu.yaml`, which has the small-batch settings; the device comes from the platform, and `setup.sh` stops when the trainer's platform is not `neuron`.
- The checks show that new weights were copied into the served model, not that the next generation used them; that comparison is tracked in #31.
- One trn2.3xlarge and one NeuronCore per side. Tensor parallelism, multi-node and trn2.48xlarge are not covered.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Containers | Upstream | Result | Verified in |
|---|---|---|---|---|---|---|---|
| 2026-12-14 | 2.34.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:5e6ce20def3e…`), `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:b348b5ff5df6…`) | AReaL `792554f` | 2 steps, grad norm 6.6688 and 0.0, 0, 194 tensors changed in the served model, 19 minutes | #17 |
