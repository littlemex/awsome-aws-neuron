# GRPO with verl on AWS Trainium

[verl](https://github.com/verl-project/verl) (Apache-2.0) is an RL framework built on Ray that looks up hardware platforms, training engines, rollout engines and weight-sync backends in registries. The [verl-hardware-plugin](https://github.com/verl-project/verl-hardware-plugin) (Apache-2.0) fills those registries for non-CUDA accelerators, AWS Trainium among them, and verl discovers it through Python entry points after `pip install`. This example runs the minimal GRPO example of the plugin's [Neuron guide](https://github.com/verl-project/verl-hardware-plugin/blob/85af1ca447bef16f869ab0be5b0c569b153abe4e/docs/accelerators/neuron/README.md) in one pod on a single trn2.3xlarge of an Amazon EKS cluster. verl, TorchTitan Neuron and vLLM Neuron are not changed. The example carries one patch of 17 lines to the plugin's rollout server, `patches/verl-hardware-plugin-sampler.patch`, and `setup.sh` makes two changes to how the plugin's installer runs; all three are listed under Known limits.

| What the plugin provides | verl registry | In this example |
|---|---|---|
| Platform | platform | `VERL_PLATFORM=aws`: device `neuron`, and Ray schedules NeuronCores |
| Training engine | model engine | TorchTitan Neuron for the actor and the frozen reference, tensor parallelism 2 |
| Rollout replica | rollout | vLLM Neuron behind verl's HTTP server, tensor parallelism 2 |
| Checkpoint engine | weight sync | `neuron_nixl`: after every step the new weights go from the trainer's HBM to the rollout's HBM over NIXL with the LIBFABRIC (EFA) backend |

The four logical NeuronCores of the trn2.3xlarge (two physical cores each, `NEURON_LOGICAL_NC_CONFIG=2`) are split two for the trainer and two for the rollout. It is a smoke test: two GRPO steps of four GSM8K prompts with two responses each, Qwen3-0.6B, as in the guide. On trn2.3xlarge the run stops at the first weight synchronization, before step 1, because the EFA device cannot register Neuron HBM (see [Known limits](#known-limits)).

| File | Purpose |
|---|---|
| `run.sh` | Applies the Job on the current `kubectl` context, waits for it, and writes the result file |
| `grpo.sh` | The pod's entry point: runs `setup.sh`, the plugin's environment check and the plugin's launcher `run_neuron.sh`, then writes the result |
| `setup.sh` | Installs the EFA user space and the CUDA driver stub that NIXL's CUDA 12 build loads, clones the plugin at `85af1ca` and applies the patch, runs the plugin's installer `setup_neuron_public.sh`, and prepares the model and the GSM8K data, both at pinned revisions |
| `patches/verl-hardware-plugin-sampler.patch` | Lets sampled rollout requests reach the plugin's CPU sampler (see Known limits) |
| `neuron_gsm8k.yaml` | The verl configuration of the plugin's guide, unchanged |
| `verl_result.py` | Reads the run's log and writes the result file |
| `kubernetes/grpo-verl.yaml` | The Job |

The plugin's installer pins every package: verl v0.10.0, TorchTitan Neuron `release-2.34.0`, vLLM Neuron `v0.32.0.1.3.0` (the commits of its [`compat/neuron.json`](https://github.com/verl-project/verl-hardware-plugin/blob/85af1ca447bef16f869ab0be5b0c569b153abe4e/compat/neuron.json)), and PyTorch 2.13 with the matching Neuron wheels, in one Python 3.12 environment that the trainer and the rollout share.

## Prerequisites

- An Amazon EKS cluster with a trn2.3xlarge node group that has its EFA interface attached, for example from [`architectures/amazon-eks`](../../../../architectures/amazon-eks/) with `EFA_INTERFACES=1`, and `kubectl` pointing at it. The node advertises `aws.amazon.com/neuron` (Neuron device plugin) and `vpc.amazonaws.com/efa` (EFA device plugin). The pod requests the whole Neuron device and the EFA interface, and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint.
- NIXL has no transport but EFA here, also within one node: without `vpc.amazonaws.com/efa` the pod stays `Pending`, and `setup.sh` stops when no EFA device is in the pod.
- The container runtime gives containers an unlimited memlock limit; `setup.sh` checks it first. The Job requests 10 CPUs and 110 GiB of memory and mounts a 32 GiB memory-backed `/dev/shm`.
- Outbound internet access from the node, to clone the plugin and its pinned sources from GitHub, install packages from PyPI, the Neuron pip repository and NVIDIA's Ubuntu repository (the CUDA driver stub), and download [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) and [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT) from Hugging Face.
- With no Trainium node (outside a Capacity Block window, or after a Spot interruption) the pod stays `Pending` and `run.sh` ends as not passed at its timeout; look at `kubectl describe pod -l app.kubernetes.io/name=grpo-verl`.

## Run on Amazon EKS

`run.sh` creates the ConfigMap with the scripts, applies the manifest on the current `kubectl` context, waits for the Job, and writes `grpo-verl-result.json` and the pod's log to `$RESULT_DIR`. It exits 0 only when the run passed (see [`examples/common`](../../../common/) for every field). Keep `RESULT_DIR` outside the checkout, because `run.sh` refuses to run on uncommitted changes.

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/training/verl/colocated
./run.sh
```

The result file ends with the example's checks:

```json
  ...
  "checks": {
    "device_is_neuron": true,
    "all_steps_ran": true,
    "gradient_finite": true,
    "weights_synced_over_nixl_every_step": true,
    "scripts_match_checkout": true
  },
  ...
  "passed": true
```

| Check | What it shows |
|---|---|
| `device_is_neuron` | verl ran with the `neuron` device of the plugin's platform |
| `all_steps_ran` | verl logged both steps |
| `gradient_finite` | Every step logged a finite gradient norm |
| `weights_synced_over_nixl_every_step` | For every step the rollout server logged `neuron_nixl applied policy step N on 2 TP workers; verified K replicated parameters`: the new weights arrived over NIXL, were loaded into the model the server runs, and the parameters every TP worker holds whole read back with the trainer's checksums |
| `scripts_match_checkout` | The pod ran the files of the checkout |

The run shows that rollout, training and the weight sync over NIXL complete on Trainium, not that the policy improves.

## Remove

`run.sh` deletes the Job and the ConfigMap when it ends. With `KEEP=1 ./run.sh` it keeps them for inspection; remove them afterwards with:

```bash
kubectl delete -f kubernetes/grpo-verl.yaml
kubectl delete configmap grpo-verl-scripts
```

## Known limits

- At `85af1ca` the plugin's installer pins TransferQueue 0.1.11 while verl v0.10.0's `verl-core` extra requires TransferQueue>=0.1.12, so the installer cannot resolve. `setup.sh` moves the pin in the installer and in the environment check to 0.1.12, and stops if the pins have moved.
- The installer ends with an import check of the training engine that needs the settings the guide sets only after installation: `venv/lib` on `LD_LIBRARY_PATH` (TorchXLA links against the `libpython3.12.so` the installer puts there), `VLLM_PLUGINS=""` and `TORCH_DEVICE_BACKEND_AUTOLOAD=0` (otherwise vLLM Neuron's runtime loads beside the training runtime in that process and it aborts with `Tried to register multiple backend fallbacks for the same dispatch key PrivateUse1`). `setup.sh` runs the installer with them.
- The plugin marks its Trainium backend experimental. Its guide targets an Ubuntu 26.04 host; this example runs on the Amazon EKS Neuron AMI (Amazon Linux 2023), whose Neuron driver is the guide's 2.32.6.0. The container's libfabric is 2.7.0amzn4.0 where the guide names 2.7.0amzn2.0, so `grpo.sh` runs the plugin's environment check without `--hardware`, which requires the exact libfabric. The result file records the node's driver, libfabric and runtime versions under `system`.
- The container image carries the Neuron runtime 2.36.8 and collectives 2.36.0 of the guide.
- vLLM Neuron `v0.32.0.1.3.0` rejects sampled requests (temperature above 0) when its V1 runner uses the CPU sampler, because vLLM's own CPU sampler cannot read that runner's sampling tensors. The plugin's rollout server replaces that sampler on every worker and rejects the options it does not implement itself, so the guard does not apply there, but at `85af1ca` the guard still runs first and every GRPO rollout request at the guide's temperature 1.0 fails with HTTP 400. `patches/verl-hardware-plugin-sampler.patch` turns the guard off in the plugin's `NeuronVLLMHttpServer` (`verl_hardware_plugin/accelerators/neuron/rollout/vllm_neuron.py`, 17 added lines); it changes no model, operator or kernel.
- The plugin selects a NeuronCore's EFA interface from a table of trn2.48xlarge PCI addresses; `grpo.sh` names the one interface the pod was given in `FI_EFA_IFACE` instead. It reads it from the pod's `/dev/infiniband/uverbs*` devices, because `/sys/class/infiniband` lists every interface of the node, 16 on a trn2.48xlarge.
- Ray counts the 12 vCPUs of a trn2.3xlarge, and the trainer and rollout workers together ask for more, so the rollout's placement group stays pending. `grpo.sh` starts Ray with `num_cpus=32`; the workers still share the node's 12 vCPUs.
- vLLM Neuron pins its workers' CPUs to the EFA interface it looks up in the same trn2.48xlarge table, and stops when that PCI address has no EFA device. The pinning is a CPU optimization, so `grpo.sh` sets `NEURON_SKIP_EFA_AFFINITY=1`, as the error message suggests.
- `neuron_nixl` has one transfer path: NIXL with the LIBFABRIC (EFA) backend, from HBM to HBM. It creates the NIXL agent with only that backend ([L155](https://github.com/verl-project/verl-hardware-plugin/blob/85af1ca447bef16f869ab0be5b0c569b153abe4e/verl_hardware_plugin/accelerators/neuron/weight_sync/nixl_transport.py#L155)), stops when it is missing ("no transport fallback is allowed", [L158](https://github.com/verl-project/verl-hardware-plugin/blob/85af1ca447bef16f869ab0be5b0c569b153abe4e/verl_hardware_plugin/accelerators/neuron/weight_sync/nixl_transport.py#L158)), refuses CPU memory ([L141](https://github.com/verl-project/verl-hardware-plugin/blob/85af1ca447bef16f869ab0be5b0c569b153abe4e/verl_hardware_plugin/accelerators/neuron/weight_sync/nixl_transport.py#L141)) and registers each slot with LIBFABRIC only ([L169](https://github.com/verl-project/verl-hardware-plugin/blob/85af1ca447bef16f869ab0be5b0c569b153abe4e/verl_hardware_plugin/accelerators/neuron/weight_sync/nixl_transport.py#L169)); the launcher also turns off libfabric's shared-memory transfer (`FI_EFA_ENABLE_SHM_TRANSFER=0`, [run_neuron.sh L17](https://github.com/verl-project/verl-hardware-plugin/blob/85af1ca447bef16f869ab0be5b0c569b153abe4e/scripts/accelerators/neuron/run_neuron.sh#L17)). The [Trn2 architecture page](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trn2-arch.html) states that "the trn2.3xlarge does not use NeuronLink interconnect or EFA networking", so this path is not available on trn2.3xlarge, within one instance or between two. On trn2.3xlarge the EFA device rejects the registration of Neuron HBM (`fi_mr_reg ... Invalid argument`, `REG_MR err -22` in the kernel log) at every size from 1 MiB to 128 MiB, while host memory registers, and the run stops at the first weight synchronization, before step 1. Use trn2.48xlarge.
- The plugin's guide lists what its Neuron backend does not support: context, expert and pipeline parallelism, packed inputs, offloading, MoE, quantization, learned critics, multimodal inputs, colocated rollout and multi-node jobs.
- `neuron_nixl` needs an instance whose EFA interfaces sit next to its Neuron devices, such as trn2.48xlarge. This example has not been verified on trn2.48xlarge or on multiple nodes.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Containers | Upstream | Result | Verified in |
|---|---|---|---|---|---|---|---|
| 2026-12-16 | 2.34.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:5e6ce20def3e…`) | verl-hardware-plugin `85af1ca`, verl v0.10.0 | Stopped before step 1: the EFA device rejects the registration of Neuron HBM (`fi_mr_reg ... Invalid argument`), in line with the [Trn2 architecture page](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trn2-arch.html): "the trn2.3xlarge does not use NeuronLink interconnect or EFA networking" | |
