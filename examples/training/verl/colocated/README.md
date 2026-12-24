# GRPO with verl on AWS Trainium

[verl](https://github.com/verl-project/verl) (Apache-2.0) is an RL framework built on Ray with a registry for hardware platforms, rollout engines and weight-sync backends. This example runs verl's separate-async GRPO trainer on a single trn2.3xlarge as a two-node Ray cluster: the FSDP2 actor on the native PyTorch `neuron` device in a pod with the Neuron PyTorch image, and verl's vLLM server on vLLM Neuron in a pod with the vLLM Neuron image. The two images carry different torch versions, so the trainer and the rollout cannot share a process; weights move between them through Ray's object store. verl is cloned at a pinned upstream commit and `patches/verl-neuron.patch` is applied on top of it.

| Pod | Image | NeuronCores | Ray node resources | Runs |
|---|---|---|---|---|
| `grpo-verl-trainer` | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `NEURON`, `trainer_node` | `verl.trainer.main_ppo`, FSDP2 actor |
| `grpo-verl-rollout` | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 | `NEURON`, `rollout_node`, `rollout_core_<n>` (head) | verl's vLLM HTTP server |

It is a smoke test: two training steps of two prompts with four samples each and 256 response tokens. Qwen3's thinking mode is off (`data.apply_chat_template_kwargs.enable_thinking=False`), so that the answers fit in 256 tokens and the GSM8K reward differs between samples. A tie-breaker of at most 0.01 in the reward keeps a group whose samples are all right or all wrong from having zero advantage. The result file lists every weight update into the server under `engine_updates`.

| File | Purpose |
|---|---|
| `run.sh` | Applies the Service and the two Jobs on the current `kubectl` context, waits for the trainer, and writes the result file |
| `setup.sh` | Clones verl at `bb7ae42a`, applies the patch, installs verl into the container keeping the container's torch, vLLM and Ray, builds the GSM8K data with verl's own script from a pinned revision of the dataset, and downloads the model. Both pods build the data because Ray may place verl's data loader on either of them |
| `constraints-rollout.txt`, `constraints-trainer.txt` | The versions of every package `setup.sh` installs, from the verified run, used as pip constraints |
| `patches/verl-neuron.patch` | The Neuron changes to verl (see below) |
| `trainer.sh`, `rollout.sh` | The two pods' entry points |
| `gsm8k_reward.py` | verl's GSM8K score with the answer taken as the last number of the response (verl's flexible method; the default strict method needs a `####` marker that the model rarely writes), plus 0.01 times the share of digit characters, so that the samples of a group never tie |
| `launch.py` | Starts `verl.trainer.main_ppo` with a Python 3.14 workaround for Hydra 1.3's argparse use |
| `verl_result.py` | Reads the trainer's log, which Ray fills with the rollout server's log too, and writes the result file |
| `kubernetes/grpo-verl.yaml` | The headless Service for the Ray head and the two Jobs |

## What the patch changes

Most changes are additions through verl's own registries; `transformer_impl.py` and `base.py` edit existing lines, as the table shows. Outside the patch, `launch.py` turns off argparse's help check for the trainer process, a Python 3.14 workaround for Hydra 1.3 ([#15](https://github.com/littlemex/awsome-aws-neuron/issues/15)).

| Change | Files | Registry | Why |
|---|---|---|---|
| A Neuron platform (`VERL_PLATFORM=aws`) | `verl/plugin/platform/platform_neuron.py`, `platform_manager.py` | `PlatformRegistry` | verl selects device, communication backend and Ray resource through the platform. In this example Ray refused a fractional request of its built-in `neuron_cores`, so the platform uses a custom resource `NEURON` |
| `neuron` as an FSDP device | `verl/workers/engine/fsdp/transformer_impl.py` | `EngineRegistry` | Each engine lists the devices it supports |
| A host-memory weight-sync backend (`ray_host`) | `verl/checkpoint_engine/ray_host_checkpoint_engine.py`, `__init__.py` | `CheckpointEngineRegistry` | verl's built-in backends need a collective library or CUDA IPC shared by both sides. It does not depend on Neuron and keeps only the latest snapshot; a reader asking for an older version fails at once, and one whose version is never published fails after `VERL_RAY_HOST_GET_TIMEOUT_S` seconds (default 1800) |
| A vLLM Neuron worker extension | `verl/workers/rollout/vllm/utils/neuron_worker_extension.py` | `worker_extension_cls` setting | vLLM Neuron loads a checkpoint once into a compiled model; the extension loads the received weights into a host-side copy and copies every loaded tensor into the live model's storage, failing when one has no match or reads back different, and logs how many tensors of the served model changed. It cannot mask banned tokens and logs a warning when verl asks for it |
| Pin a resource pool to a node (`VERL_POOL_NODE_RESOURCES`) | `verl/single_controller/ray/base.py` | none (the only change to verl's core) | Without it the trainer pool can be placed on the rollout node |

The patch is a modification of verl and stays under verl's Apache-2.0 license. It is not yet proposed to verl; the proposal is tracked in [#16](https://github.com/littlemex/awsome-aws-neuron/issues/16), with [#14](https://github.com/littlemex/awsome-aws-neuron/issues/14) and [#15](https://github.com/littlemex/awsome-aws-neuron/issues/15) for the Python 3.14 issues.

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- The node group advertises the `aws.amazon.com/neuroncore` resource (Neuron device plugin); each pod requests one NeuronCore and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint. One trn2.3xlarge has four (logical NeuronCores, at the default of two physical cores each).
- The node's NeuronCore 0 is not used by another workload. In the vLLM Neuron image of this example, the server ran on the first NeuronCore of the device whatever `NEURON_RT_VISIBLE_CORES` said (see Known limits).
- Outbound internet access from the nodes, to clone verl, install packages from PyPI and download [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) and [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT) from Hugging Face, both at pinned revisions.
- With no Trainium node (outside a Capacity Block window, or after a Spot interruption) the pods stay `Pending` and `run.sh` ends as not passed at its timeout; look at `kubectl describe pod -l app.kubernetes.io/name=grpo-verl`.

## Run on Amazon EKS

`run.sh` creates the ConfigMap with the scripts, applies the manifest on the current `kubectl` context, waits for the trainer Job, and writes `grpo-verl-trainer-result.json` and the logs of every container to `$RESULT_DIR`. It exits 0 only when the run passed (see [`examples/common`](../../../common/) for every field). `RESULT_DIR` defaults to `~/awsome-aws-neuron-results`; keep it outside the checkout, because `run.sh` refuses to run on uncommitted changes.

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/training/verl/colocated
./run.sh
```

A run takes about 30 minutes; most of it is package installation and the Neuron compilation of the first step. The result file ends with the example's checks:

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
| `gradient_nonzero_once` | At least one step had a non-zero gradient norm. The tie-breaker in the reward makes a zero unlikely; without it, a run whose groups were all right or all wrong had a zero gradient in both steps |
| `engine_loaded_every_step` | The rollout engine copied weights into the model it serves at least as many times as there were steps, the same number of tensors each time. The copy fails, instead of skipping, when a loaded tensor has no tensor of the same name and shape in the served model, when an update loads a different set of tensors than the first one, or when a copied tensor reads back different |
| `engine_weights_changed` | At least one update changed the values of a tensor of the model the engine serves; the patch compares each tensor of the served model with the loaded one before copying it |
| `scripts_match_checkout` | The pod ran the files of the checkout |

In the verified run, the gradient norm was 16.67 and 7.67, the mean reward 0.0005 and 0.6258 (the GSM8K score plus the tie-breaker), and `timing_s/update_weights` 8.38 s and 7.56 s. The engine logged 3 updates of 255 tensors each, with 0, 191, 186 tensors of the served model changed: the first update carries the weights before any training step. The plugin gave the trainer core 1 and the rollout core 3, so the rollout ran on core 0 outside both pods' allocations (`rollout_core_in_allocation: false`), with core 0 free as the prerequisites ask.

The run shows that rollout, training and the weight update into the engine complete on Trainium, not that the policy improves.

## Remove

`run.sh` deletes the Service, the two Jobs and the ConfigMap when it ends. With `KEEP=1 ./run.sh` it keeps them for inspection; remove them afterwards with:

```bash
kubectl delete -f kubernetes/grpo-verl.yaml
kubectl delete configmap grpo-verl-scripts
```

## Known limits

- In the vLLM Neuron image of this example, the server ran on the first NeuronCore of the device whatever `NEURON_RT_VISIBLE_CORES` said, while the device plugin may give core 0 to the trainer pod. The rollout pod publishes the core it was given as the Ray resource `rollout_core_<n>`, and a trainer pod given core 0 takes core `<n>` instead. When neither pod was given core 0, the rollout still runs on core 0, outside both pods' allocations, and `trainer.sh` prints a warning; the run then fails when another workload on the node uses core 0, which is why it is a prerequisite. The result file records, under `cores`, the cores the plugin gave each side, the ones each side ran on, and `rollout_core_in_allocation`; the verified runs took the branch shown there. The trainer pod has a pod affinity to the rollout pod, so that both use the same device.
- vLLM Neuron rejects eager mode and requests for log probabilities, so the recipe sets `enforce_eager=False` and `calculate_log_probs=False`, and turns off prefix caching, chunked prefill and sleep mode.
- verl's dataloader workers lose the dataset on Python 3.14, so the recipe sets `data.dataloader_num_workers=0` ([#14](https://github.com/littlemex/awsome-aws-neuron/issues/14)).
- verl declares a Python range that excludes 3.14, so `setup.sh` installs it with `--ignore-requires-python`. The trainer installs vLLM 0.33.0 and transformers 5.18.0 without dependencies, only for the vLLM config types verl imports; the Neuron PyTorch image has no vLLM. `launch.py` works around Hydra 1.3 on Python 3.14 ([#15](https://github.com/littlemex/awsome-aws-neuron/issues/15)).
- verl's platform is process-wide, so both pods use the Neuron platform. A trainer on one accelerator family and a rollout on another is not covered.
- The checks show that new weights were copied into the served model, not that the next generation used them; that comparison is tracked in #31.
- One NeuronCore per side. Tensor parallelism, multi-node and trn2.48xlarge are not covered.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Containers | Upstream | Result | Verified in |
|---|---|---|---|---|---|---|---|
| 2026-12-14 | 2.34.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:5e6ce20def3e…`), `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:b348b5ff5df6…`) | verl `bb7ae42` | 2 steps, grad norm 16.67 and 7.67, 0, 191, 186 tensors changed in the served model, 21 minutes | #17 |
