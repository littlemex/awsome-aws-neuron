# GRPO with verl on two Trainium nodes: training and rollout disaggregated

This is the two-node variant of [`examples/training/verl/colocated`](../verl/colocated/): the same GRPO smoke test (verl v0.10.0, the [verl-hardware-plugin](https://github.com/verl-project/verl-hardware-plugin) Neuron backend, TorchTitan Neuron, vLLM Neuron, `neuron_nixl` weight sync), but the trainer and the vLLM Neuron rollout each get the whole Neuron device and the EFA interface of their *own* trn2.48xlarge, on two different nodes, instead of sharing one node's four logical NeuronCores. Read `../verl/colocated/README.md` first; this file only covers what is different here.

| | `verl/colocated` (single node) | `grpo-verl-two-node` (this example) |
|---|---|---|
| Nodes | 1 | 2 |
| Trainer | 2 logical NeuronCores of the node's one device | 2 logical NeuronCores of its own device, on node A |
| Rollout | 2 logical NeuronCores of the *same* device | 2 logical NeuronCores of its own device, on node B |
| Weight sync | NIXL/LIBFABRIC, same host | NIXL/LIBFABRIC, across the two nodes' EFA interfaces |
| Pods | 1 (one Job) | 2 (a head Job for the trainer, a worker Job for the rollout) |

## How the two nodes are tied together

verl's Ray resource pools (`verl/single_controller/ray/base.py`) place the trainer's and the rollout's actors with placement groups that request the plugin's `neuron_cores` custom resource, summed across every node of the Ray cluster -- not necessarily the node the driver runs on. This example starts that cluster across two pods instead of inside one process:

- **Head pod** (`grpo-head.sh`): runs `ray start --head --resources='{"neuron_cores": 2}'`, waits for the worker to join, then runs the plugin's launcher by hand (the same final command as `scripts/accelerators/neuron/run_neuron.sh`, which this is a copy of with one line added: `++ray_kwargs.ray_init.address=auto`, so verl's own `ray.init()` joins this two-node cluster instead of starting a new one-node cluster embedded in the driver process, which is what `run_neuron.sh` does and what its own guard refuses to do beside an already-running raylet).
- **Worker pod** (`grpo-worker.sh`): runs `ray start --address=<head>:6379 --resources='{"neuron_cores": 2}'` to join. Because each node advertises only 2 `neuron_cores` and the trainer and the rollout each need a 2-core bundle on one node, Ray can only satisfy both by putting one on each node -- the same bin-packing argument `../verl/colocated/README.md` makes for the single-node case, applied to two nodes with 2 of the 4 logical NeuronCores used each.
- A headless `Service` per pod gives the other pod a stable DNS name (`grpo-verl-two-node-head` for the worker's `ray start --address`, `grpo-verl-two-node-worker` for the head's SSH below); `podAntiAffinity` on the shared label keeps the two pods off the same node, as `micro-benchmarks/nccom-test-efa` does for its launcher and worker.

"Head pod" and "worker pod" name which pod runs `ray start --head` versus `ray start --address=...`, not which role (trainer or rollout) ends up on which node: Ray's placement group bin-packs each role's 2-`neuron_cores` bundle onto whichever node has them free, so either arrangement is valid and has been observed across runs. Read which node actually carried which role off `head_efa_bytes_delta` / `worker_efa_bytes_delta` below -- the sender's bytes show up under `tx_bytes`/`rdma_write_bytes`, the receiver's under `rx_bytes`/`rdma_write_recv_bytes`.

## Evidence that the two nodes, not one, carried the run

The result records what `../verl/colocated/README.md`'s table already covers (steps, gradient norm, weight-sync timing), plus, reusing `micro-benchmarks/nccom-test-efa`'s technique:

| Check | What it shows |
|---|---|
| `trainer_and_rollout_on_different_nodes` | The head pod's and the worker pod's `spec.nodeName` differ |
| `efa_bytes_moved_on_head` / `efa_bytes_moved_on_worker` | A byte counter of *each* node's own EFA interface (`rdma statistic show link <ibdev>/1`) increased from before to after the run, read with `efa_iface.sh` (a copy of the script of the same name in `micro-benchmarks/nccom-test-efa`) and `hw_counters.sh` (started as a copy of that example's script; see its own header comment for why it reads the `rdma` tool instead of that script's `/sys/class/infiniband/<ibdev>/ports/1/hw_counters/`, which does not exist on this cluster) |

The head pod reads the worker pod's counters over SSH, with a keypair `run.sh` generates fresh for the run and that authorizes nothing else (see `kubernetes/grpo-verl-two-node.yaml`), the same mechanism `micro-benchmarks/nccom-test-efa/launcher.sh` uses to read its worker's counters.

On every real run so far, the rollout's own confirmation line (`neuron_nixl applied policy step N on M TP workers; verified K replicated parameters`, from `verl_hardware_plugin`'s `vllm_neuron.py`, on the worker pod) did not reach the head pod's captured log, although training otherwise completed cleanly and moved the expected bytes over EFA every step. `grpo_two_node_result.py` additionally accepts the trainer side's own `neuron_nixl rank R exported N HF buckets at policy step S for T TP receivers` line (which is captured reliably) as evidence the step synced: `verl/checkpoint_engine/base.py`'s `CheckpointEngineManager.update_weights()` only starts exporting policy step `S+1` after policy step `S`'s ticket is reported committed by the rollout side, so an `exported ... policy step S` line for every `S` up to the run's last step already proves every earlier step's apply completed on the rollout side, independent of whether that one rollout-side log line was captured.

## Prerequisites

Two trn2.48xlarge nodes with their EFA interfaces attached, in the same cluster as `../verl/colocated/README.md` describes for one. Each pod requests one whole Neuron device and one EFA interface; the EFA interface each pod gets does not need to be able to talk to the other's at the IP level only -- EFA's RDMA path between two trn2.48xlarge nodes is what the result's `efa_bytes_moved_on_*` checks are for.

`GRPO_NEURON_DEVICES=1` (the default, TP<=2) needs nothing beyond the above and schedules with the cluster's own default scheduler. A higher value (`GRPO_NEURON_DEVICES=4` for TP=8, confirmed; 2 and 16 were rejected outright by `k8s-neuron-scheduler` with "does not support requests for device: N") requests more than one Neuron device per pod, which `run.sh` routes through a scheduler extender named `my-scheduler`, paired with `k8s-neuron-scheduler`, that must already be deployed into `kube-system` on the cluster before this value is set; deploying that extender pair is outside the scope of this example.

## Run on Amazon EKS

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
cd examples/training/grpo-verl-two-node
./run.sh
```

`run.sh` additionally generates the SSH keypair of the run before calling `../../common/run_example.py`; see `../verl/colocated/README.md`'s "Run on Amazon EKS" and "Remove" sections, which apply unchanged (`KEEP=1`, `RESULT_DIR`, cleanup of the manifest's objects and the ConfigMap).

## Weight-sync efficiency across model sizes and bucket sizes

`run.sh` can pick the model and the weight-sync bucket size (`MODEL_HF_REPO`, `update_weights_bucket_megabytes`
through `GRPO_ROLLOUT_OVERRIDES`), and `GRPO_TIMING_VARIANT` switches which of four patches on top of
verl-hardware-plugin is applied (see "Known limits" below). These exist because of what a sweep across model
sizes, bucket sizes and the plugin's own weight-sync code found on this hardware:

- **Model size and bucket size do not change the effective bandwidth; only parallelism (TP) does.** Qwen3-0.6B
  and Qwen3-1.7B (both TP=2, one device/one EFA interface per pod) synced at 1.29 GB/s and 1.40 GB/s
  respectively -- the time scales with the bytes sent, not with some fixed per-sync cost. Doubling the bucket
  size from 64 MiB to 128 MiB changed nothing (within measurement noise); 512 MiB failed outright with a NIXL
  slot-registration size mismatch, not a resource limit. Dropping TP from 2 to 1 (one receiver instead of two)
  doubled the wall-clock time for the same bytes, confirming TP is the knob that matters. `sleep_mode` and
  `free_cache_engine` are rejected outright by the plugin on Trainium (`ValueError`, not a timeout). Qwen3-1.7B
  at TP=2 also hit a Neuron HBM limit on the second training step (not weight-sync related); going past it, or
  past Qwen3-1.7B to a larger model, needs TP>=4, which needs more than one Neuron device/EFA interface per
  pod -- the last commit in this branch adds that (`GRPO_NEURON_DEVICES`).
- **The bottleneck was never the EFA transfer itself.** Instrumenting the plugin's checkpoint-engine, NIXL
  transport and receiving worker with timing logs (`patches/verl-hardware-plugin-timing.patch`) at steady
  state (Qwen3-0.6B, 64 MiB buckets, TP=2) showed the NIXL RDMA transfer running at 19.4 GB/s -- 81% of the
  single-EFA-interface NIXL peak this cluster had separately measured at 24 GB/s. The receiving side's
  `slot.to("cpu")` step, which copies each received NIXL slot from Neuron HBM to a freshly allocated,
  non-page-locked host buffer before applying it to the live model weights, accounted for 48.7% of the
  receiver's time on its own -- the dominant cost, not the transfer.
- **Two fixes, applied and measured on this same hardware.** `patches/verl-hardware-plugin-timing-fixed.patch`
  reuses one host buffer across calls instead of allocating a new one every time: nixl_send_seconds dropped
  from 1.170 s to 0.653 s (1.79x), effective bandwidth rose from 1.29 to 2.30 GB/s, with the sent byte count
  unchanged (confirmed against the EFA counters). `patches/verl-hardware-plugin-timing-fixed2.patch` goes
  further: weight fragments that cover a contiguous row range of the target tensor (most of them -- about 69%
  in this workload) are copied device-to-device with no host round trip at all, since that copy pattern was
  already safe; only the remaining, genuinely strided fragments (a fused QKV projection's column slice is the
  common case) still go through the host. That raised the effective bandwidth to 3.28 GB/s (2.55x over the
  unmodified baseline), and the host-staged fragments' own share of the receiver's time dropped to about 76%
  of what had been a smaller total.
- **The remaining host-staged (strided) fragments were deliberately not made device-direct.** The plugin's own
  Neuron "lite" runtime comment (and a more advanced implementation of the same function the plugin's upstream
  has in a separate, not-yet-released branch) says an eager device-to-device `copy_()` on that runtime ignores
  the destination's stride and writes a flat run of elements instead -- corrupting data past the intended
  column range, not just inside it. A standalone, NIXL/EFA-free single-device test (12 shapes from 16x8 to
  2048x3072, 5 trials each) reproduced exactly that: the contiguous-row control group matched a CPU-computed
  expected value in all 10 trials; every one of 60 strided trials corrupted data, 46% of the corrupted
  elements landing outside the intended column range, and the corrupted values matched the "flat, stride-
  ignoring write" prediction bit for bit in every trial. So this branch does not add a `fixed3` patch that
  removes the host round trip entirely -- the data-corruption risk for strided writes on this runtime is real,
  not theoretical. A follow-up, equally hardware-tested check found `index_copy_()` (a different kernel, not
  subject to the same bug) gets every one of 36 trials bit-exact and about 6x faster than copying row by row,
  making it a promising next step -- but only for the specific 2D, last-dimension-strided shape tested; porting
  it into `apply_box()` would first need every strided shape that function actually sees enumerated and
  checked the same way, which this branch does not attempt.

## Known limits

Everything `../verl/colocated/README.md`'s Known limits section lists applies here too (the TransferQueue pin, the sampler guard, the EFA interface naming, `NEURON_SKIP_EFA_AFFINITY`, `neuron_nixl`'s one transport). In addition:

- The plugin's Neuron guide lists multi-node jobs as outside its supported configuration. That statement is about one role (the trainer, or the rollout replica) spanning more than one node -- `verl_hardware_plugin/accelerators/neuron/rollout/vllm_neuron.py` enforces `nnodes == 1` for the rollout replica specifically. Both roles stay `nnodes: 1` in `neuron_gsm8k.yaml`, unchanged from the single-node example; what moves across two nodes here is which of the two roles each node carries, not either role's own node count.
- `grpo-head.sh` is not `run_neuron.sh` plus a flag: it reproduces run_neuron.sh's body because that script's own guard ("An existing Ray cluster is running... this script will not stop it") refuses to run beside the raylet this example's head pod starts on purpose. If the plugin's launcher changes, this copy needs the same change by hand.
- Both pods run `setup.sh` in full, including the model and dataset download, because the rollout engine on the worker pod loads `actor_rollout_ref.model.path` from its own pod's local filesystem, not the head pod's.
- Which pod ends up running the trainer versus the rollout is Ray's placement-group decision, not fixed by this example (see "How the two nodes are tied together" above); it has flipped between runs on the same cluster.
- The rollout-side `neuron_nixl applied policy step N on M TP workers; verified K replicated parameters` confirmation line is not always captured in the head pod's aggregated log even on a run that otherwise trains cleanly (see "Evidence" above); `grpo_two_node_result.py` also accepts the trainer-side export line as proof, and does not depend on this line being present.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Containers | Upstream | Result | Verified in |
|---|---|---|---|---|---|---|---|
| 2026-12-23 | 2.34.0 | trn2.48xlarge, 2 nodes, Capacity Block | Amazon EKS 1.36 | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:5e6ce20def3e…`) | verl-hardware-plugin `85af1ca`, verl v0.10.0 | Qwen3-0.6B, `GRPO_NEURON_DEVICES=1` (default), 2 steps, grad norm 0.0 and 2.148, weights synced over NIXL/EFA every policy step (0, 1, 2), ~4.51 GiB moved each way between the two nodes' EFA interfaces with an exact sender/receiver byte match, 8 minutes | this PR |
| 2026-12-24 | 2.34.0 | trn2.48xlarge, 2 nodes, Capacity Block | Amazon EKS 1.36 | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:5e6ce20def3e…`) | verl-hardware-plugin `85af1ca`, verl v0.10.0 | Qwen3-4B, `GRPO_NEURON_DEVICES=8` (TP=8, 8 Neuron devices and 8 EFA interfaces per pod), 2 steps, grad norm 0.0 and 1.40, weights synced over NIXL/EFA every policy step, ~24.66 GiB moved each way between the two nodes' EFA interfaces with an exact sender/receiver byte match, 11 minutes | this PR |
