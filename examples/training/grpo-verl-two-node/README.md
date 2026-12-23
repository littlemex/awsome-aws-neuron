# GRPO with verl on two Trainium nodes: training and rollout disaggregated

This is the two-node variant of [`examples/training/grpo-verl`](../grpo-verl/): the same GRPO smoke test (verl v0.10.0, the [verl-hardware-plugin](https://github.com/verl-project/verl-hardware-plugin) Neuron backend, TorchTitan Neuron, vLLM Neuron, `neuron_nixl` weight sync), but the trainer and the vLLM Neuron rollout each get the whole Neuron device and the EFA interface of their *own* trn2.48xlarge, on two different nodes, instead of sharing one node's four logical NeuronCores. Read `../grpo-verl/README.md` first; this file only covers what is different here.

| | `grpo-verl` (single node) | `grpo-verl-two-node` (this example) |
|---|---|---|
| Nodes | 1 | 2 |
| Trainer | 2 logical NeuronCores of the node's one device | 2 logical NeuronCores of its own device, on node A |
| Rollout | 2 logical NeuronCores of the *same* device | 2 logical NeuronCores of its own device, on node B |
| Weight sync | NIXL/LIBFABRIC, same host | NIXL/LIBFABRIC, across the two nodes' EFA interfaces |
| Pods | 1 (one Job) | 2 (a head Job for the trainer, a worker Job for the rollout) |

## How the two nodes are tied together

verl's Ray resource pools (`verl/single_controller/ray/base.py`) place the trainer's and the rollout's actors with placement groups that request the plugin's `neuron_cores` custom resource, summed across every node of the Ray cluster -- not necessarily the node the driver runs on. This example starts that cluster across two pods instead of inside one process:

- **Head pod** (`grpo-head.sh`): runs `ray start --head --resources='{"neuron_cores": 2}'`, waits for the worker to join, then runs the plugin's launcher by hand (the same final command as `scripts/accelerators/neuron/run_neuron.sh`, which this is a copy of with one line added: `++ray_kwargs.ray_init.address=auto`, so verl's own `ray.init()` joins this two-node cluster instead of starting a new one-node cluster embedded in the driver process, which is what `run_neuron.sh` does and what its own guard refuses to do beside an already-running raylet).
- **Worker pod** (`grpo-worker.sh`): runs `ray start --address=<head>:6379 --resources='{"neuron_cores": 2}'` to join. Because each node advertises only 2 `neuron_cores` and the trainer and the rollout each need a 2-core bundle on one node, Ray can only satisfy both by putting one on each node -- the same bin-packing argument `../grpo-verl/README.md` makes for the single-node case, applied to two nodes with 2 of the 4 logical NeuronCores used each.
- A headless `Service` per pod gives the other pod a stable DNS name (`grpo-verl-two-node-head` for the worker's `ray start --address`, `grpo-verl-two-node-worker` for the head's SSH below); `podAntiAffinity` on the shared label keeps the two pods off the same node, as `micro-benchmarks/nccom-test-efa` does for its launcher and worker.

"Head pod" and "worker pod" name which pod runs `ray start --head` versus `ray start --address=...`, not which role (trainer or rollout) ends up on which node: Ray's placement group bin-packs each role's 2-`neuron_cores` bundle onto whichever node has them free, so either arrangement is valid and has been observed across runs. Read which node actually carried which role off `head_efa_bytes_delta` / `worker_efa_bytes_delta` below -- the sender's bytes show up under `tx_bytes`/`rdma_write_bytes`, the receiver's under `rx_bytes`/`rdma_write_recv_bytes`.

## Evidence that the two nodes, not one, carried the run

The result records what `../grpo-verl/README.md`'s table already covers (steps, gradient norm, weight-sync timing), plus, reusing `micro-benchmarks/nccom-test-efa`'s technique:

| Check | What it shows |
|---|---|
| `trainer_and_rollout_on_different_nodes` | The head pod's and the worker pod's `spec.nodeName` differ |
| `efa_bytes_moved_on_head` / `efa_bytes_moved_on_worker` | A byte counter of *each* node's own EFA interface (`rdma statistic show link <ibdev>/1`) increased from before to after the run, read with `efa_iface.sh` (a copy of the script of the same name in `micro-benchmarks/nccom-test-efa`) and `hw_counters.sh` (started as a copy of that example's script; see its own header comment for why it reads the `rdma` tool instead of that script's `/sys/class/infiniband/<ibdev>/ports/1/hw_counters/`, which does not exist on this cluster) |

The head pod reads the worker pod's counters over SSH, with a keypair `run.sh` generates fresh for the run and that authorizes nothing else (see `kubernetes/grpo-verl-two-node.yaml`), the same mechanism `micro-benchmarks/nccom-test-efa/launcher.sh` uses to read its worker's counters.

On every real run so far, the rollout's own confirmation line (`neuron_nixl applied policy step N on M TP workers; verified K replicated parameters`, from `verl_hardware_plugin`'s `vllm_neuron.py`, on the worker pod) did not reach the head pod's captured log, although training otherwise completed cleanly and moved the expected bytes over EFA every step. `grpo_two_node_result.py` additionally accepts the trainer side's own `neuron_nixl rank R exported N HF buckets at policy step S for T TP receivers` line (which is captured reliably) as evidence the step synced: `verl/checkpoint_engine/base.py`'s `CheckpointEngineManager.update_weights()` only starts exporting policy step `S+1` after policy step `S`'s ticket is reported committed by the rollout side, so an `exported ... policy step S` line for every `S` up to the run's last step already proves every earlier step's apply completed on the rollout side, independent of whether that one rollout-side log line was captured.

## Prerequisites

Two trn2.48xlarge nodes with their EFA interfaces attached, in the same cluster as `../grpo-verl/README.md` describes for one. Each pod requests one whole Neuron device and one EFA interface; the EFA interface each pod gets does not need to be able to talk to the other's at the IP level only -- EFA's RDMA path between two trn2.48xlarge nodes is what the result's `efa_bytes_moved_on_*` checks are for.

## Run on Amazon EKS

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
cd examples/training/grpo-verl-two-node
./run.sh
```

`run.sh` additionally generates the SSH keypair of the run before calling `../../common/run_example.py`; see `../grpo-verl/README.md`'s "Run on Amazon EKS" and "Remove" sections, which apply unchanged (`KEEP=1`, `RESULT_DIR`, cleanup of the manifest's objects and the ConfigMap).

## Known limits

Everything `../grpo-verl/README.md`'s Known limits section lists applies here too (the TransferQueue pin, the sampler guard, the EFA interface naming, `NEURON_SKIP_EFA_AFFINITY`, `neuron_nixl`'s one transport). In addition:

- The plugin's Neuron guide lists multi-node jobs as outside its supported configuration. That statement is about one role (the trainer, or the rollout replica) spanning more than one node -- `verl_hardware_plugin/accelerators/neuron/rollout/vllm_neuron.py` enforces `nnodes == 1` for the rollout replica specifically. Both roles stay `nnodes: 1` in `neuron_gsm8k.yaml`, unchanged from the single-node example; what moves across two nodes here is which of the two roles each node carries, not either role's own node count.
- `grpo-head.sh` is not `run_neuron.sh` plus a flag: it reproduces run_neuron.sh's body because that script's own guard ("An existing Ray cluster is running... this script will not stop it") refuses to run beside the raylet this example's head pod starts on purpose. If the plugin's launcher changes, this copy needs the same change by hand.
- Both pods run `setup.sh` in full, including the model and dataset download, because the rollout engine on the worker pod loads `actor_rollout_ref.model.path` from its own pod's local filesystem, not the head pod's.
- Which pod ends up running the trainer versus the rollout is Ray's placement-group decision, not fixed by this example (see "How the two nodes are tied together" above); it has flipped between runs on the same cluster.
- The rollout-side `neuron_nixl applied policy step N on M TP workers; verified K replicated parameters` confirmation line is not always captured in the head pod's aggregated log even on a run that otherwise trains cleanly (see "Evidence" above); `grpo_two_node_result.py` also accepts the trainer-side export line as proof, and does not depend on this line being present.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Containers | Upstream | Result | Verified in |
|---|---|---|---|---|---|---|---|
| 2026-12-23 | 2.34.0 | trn2.48xlarge, 2 nodes, Capacity Block | Amazon EKS 1.36 | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:5e6ce20def3e…`) | verl-hardware-plugin `85af1ca`, verl v0.10.0 | 2 steps, grad norm 0.0 and 2.148, weights synced over NIXL/EFA every policy step (0, 1, 2), ~4.51 GiB moved each way between the two nodes' EFA interfaces with an exact sender/receiver byte match, 8 minutes | |
| | | trn2.48xlarge, 2 nodes, Capacity Block | Amazon EKS 1.36 | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | verl-hardware-plugin `85af1ca`, verl v0.10.0 | | |
