# NIXL weight-sync transfer on two Trainium 2 nodes

A prior measurement (`nixl-matrix/NIXL-MATRIX.md` in this repository's weight-sync work) found that
registering Neuron HBM directly with nixl's LIBFABRIC backend (the raw virtual address nixl needs,
not nixl's own CPU-tensor registration path) moves one tensor over one EFA interface between two
trn2.48xlarge nodes at 24.06 GB/s, against 1.19 GB/s for host DRAM over nixl's UCX/TCP backend.
That matrix measured one device, one EFA interface, one tensor at a time -- not the shape a real
RL weight-sync transfer (training ranks pushing an updated policy's weights to inference ranks)
actually has: every device of a node moving at once, over its own EFA interface, and hundreds of
separately allocated parameter tensors rather than one buffer. This example measures that shape,
on real trn2.48xlarge hardware, and turns it into a runnable reference.

| File | Purpose |
|---|---|
| `run.sh` | Detects the instance type, sizes the pods, applies the manifest on the current `kubectl` context, waits for it, and writes the result file |
| `target.sh` | The target pod's entry point: allocates and registers the devices' buffers, fills a verification prefix, and waits for the initiator's reads |
| `initiator.sh` | The initiator pod's entry point: resolves the target Service to an IP, runs the chosen workload's `--mode initiator` process (the side that posts the RDMA READs and times them), and writes the result |
| `nixl_common.py` | The Neuron-device-to-EFA-interface pairing and the raw-HBM-address lookup nixl's LIBFABRIC backend needs, plus the ~400-tensor shape generator for the tensors workload |
| `fanout_bench.py` | Task 1: all 16 devices' processes transferring in parallel, one EFA interface each, swept over concurrency and size |
| `tensor_bench.py` | Task 2: one xfer holding every tensor's descriptor vs. one xfer per tensor, for the ~400-tensor set `nixl_common.qwen3_8b_like_tensors()` builds |
| `result_builder.py` | Builds the result file from whichever workload's raw JSON and the before/after EFA hardware counters |
| `efa_iface.sh`, `hw_counters.sh`, `setup_env.sh` | The same per-pod EFA-interface-listing, hardware-counter and venv-bootstrap helpers `micro-benchmarks/nccom-test-efa` already uses |
| `kubernetes/nixl-weight-transfer.yaml` | A headless Service for the target pod and the two Jobs |

## Device-to-EFA pairing

trn2.48xlarge exposes 16 physical Neuron devices and 16 EFA interfaces, one per device, not one
NIC shared by all of them. Neither nixl nor `torch_neuronx` has a public call for "the EFA
interface behind this device"; `nixl_common.efa_interface()` adapts
[verl-project/verl-hardware-plugin's `NixlEndpoint`](https://github.com/verl-project/verl-hardware-plugin/blob/2c3591439bdc77b0a0cb4ff37a9648bbfc42bda9/verl_hardware_plugin/accelerators/neuron/weight_sync/nixl_transport.py#L75-L182)
(the same source this repository's `examples/training/grpo-verl` already carries for the
single-device case): a fixed table (`EFA_ADDR_TABLE`) maps a Neuron device's `/dev/neuronN` minor
number to the PCI bus address of the EFA NIC on the same PCIe root complex, then
`/sys/bus/pci/devices/0000:<addr>:00.0/infiniband` names that NIC's `ibdev`. This was confirmed on
this cluster, not assumed from the table alone: walking every one of the 16 entries resolved to a
distinct `ibdev`, and `fanout_bench.py`'s own EFA-byte-counter check (below) confirms the initiator
process bound to each device actually moved its bytes over that device's own interface rather than
all funnelling through one.

## Task 1: all 16 devices in parallel

```bash
NIXL_WT_WORKLOAD=fanout ./run.sh   # the default
```

Each of the 16 device processes in the initiator pod opens its own nixl agent (named uniquely per
device -- see "Known limits") and reads from the matching device process in the target pod, over
its own paired EFA interface (above), at concurrency 1, 2, 4, 8 and 16 devices, 1024 MiB and 4096
MiB per device, 3 repetitions each. `fanout_bench.py`'s own module docstring and inline comments
record, for each bug this took to get working on real two-pod, 16-device concurrency, which log on
which side showed it and why the fix is what it is; this README only summarizes the result.

### Result

| Devices (EFA interfaces) | 1024 MiB/device, aggregate GB/s | 4096 MiB/device, aggregate GB/s |
|---|---|---|
| 1 | 24.0 | 24.0 |
| 2 | 47.5 | 47.5 |
| 4 | 94.8 | 94.8 |
| 8 | 188.3 | 189.1 |
| 16 | 383.6 | 384.9 |

Aggregate throughput scales linearly with device count (within 2% of `k x` the 1-device number
at every `k`), which is what one EFA interface genuinely dedicated to each device predicts and
what a shared or contended interface would not produce.

`result_builder.py`'s `efa_bytes_moved` check reads the initiator pod's own EFA hardware counters
(`hw_counters.sh`, summed over all 16 interfaces) before and after the whole sweep and confirms
they increased; the sweep that produced the table above moved
`665,719,930,880` bytes by `rdma_read_bytes`, which matches, byte for byte, the sweep's own
accounting of every phase's `concurrency x (reps + 1) x size_per_device` (the `+1` is one untimed
priming transfer per device per phase; see "Known limits") summed across all ten phases. The
target pod's own `rdma_read_bytes` stays flat throughout -- expected, not a sign the transfer
missed EFA: a nixl RDMA READ is driven entirely by the initiator, and the target side of an RDMA
READ does not touch this counter (confirmed in the earlier NIXL-MATRIX.md work and reconfirmed
here).

## Task 2: many small tensors, batched vs. one at a time

```bash
NIXL_WT_WORKLOAD=tensors ./run.sh
```

`nixl_common.qwen3_8b_like_tensors()` builds a 399-tensor, ~15.6 GiB list shaped like a dense ~8B
decoder's named parameters (Qwen3-8B's published config: 36 layers, hidden size 4096, 32 query /
8 kv heads, head dim 128, intermediate size 12288, vocab 151936) -- a stand-in for "a real
checkpoint's many separately allocated tensors," not a claim about this specific architecture: a
weight-sync transfer moves one tensor per named parameter regardless of which model it came from,
so only the per-layer tensor *count* needs to be realistic, not the exact shapes. One device
registers all 399 tensors once, then times reading them with nixl's own multi-descriptor
`initialize_xfer()` (one call, 399 descriptors) against reading them one `initialize_xfer()` call
per tensor, 3 repetitions each.

### Result

| Mode | Aggregate GB/s |
|---|---|
| Batched (1 xfer, 399 descriptors) | 23.9-24.1 |
| Per-tensor (399 xfers) | 23.0-23.1 |

Batched is about 4% faster than one-xfer-per-tensor at this tensor count and these sizes (2 KiB to
1.2 GiB each) -- real, but small next to the roughly 1,000x range of this benchmark's two single-
device-vs-all-16-devices numbers above; a weight-sync transport should not expect batching alone
to close a bandwidth gap, only to shave call overhead. Both modes' `*_verified` checks confirm the
first tensor's contents, read back after the transfer, match the pattern the target wrote.

## Optional UCX/TCP path

`NIXL_WT_MEM=cpu NIXL_WT_BACKEND=UCX ./run.sh` runs either workload over host DRAM and nixl's UCX
backend instead of Neuron HBM and LIBFABRIC -- the same two axes the original NIXL-MATRIX.md
measurement varied (device-pinned HBM over EFA vs. host DRAM over TCP). That earlier measurement
found 1.19 GB/s for one transfer over this path, a two-order-of-magnitude difference from the
HBM/EFA numbers above; this example's own scripts have not re-measured it (the real work this
example exists for is the HBM/EFA shape, above), so this path is offered for comparison, not
reported as a result row here.

## Prerequisites

- An Amazon EKS cluster with a Trainium node group of two nodes of the same type, each with its
  EFA interface(s) attached (see `micro-benchmarks/nccom-test-efa`'s own Prerequisites, which this
  mirrors). Each pod requests the whole Neuron device(s) and EFA interface(s) of its node (see
  "Instance sizing") and tolerates the `aws.amazon.com/neuron` `NoSchedule` taint; the manifest's
  `podAntiAffinity` places the two pods on different nodes.
- No outbound internet access is needed once the one-time venv bootstrap (`setup_env.sh`) has
  cached its install under `/opt/venv` on each node -- the first run against a fresh node pulls
  `torch-neuronx`, `nixl` and `nixl-cu12` from the Neuron pip index and a CUDA stub package (nixl's
  prebuilt LIBFABRIC plugin `dlopen`s `libcuda.so.1` even on a Neuron-only host), which needs it.

## Instance sizing

Sized the same way, and from the same per-instance-type table, as `micro-benchmarks/nccom-test-efa`:

| Instance | Neuron devices / pod | EFA interfaces / pod | Pod memory |
|---|---|---|---|
| trn2.3xlarge | 1 | 1 | 16Gi |
| trn2.48xlarge | 16 | 16 | 96Gi |

`fanout_bench.py`'s own concurrency sweep still runs on trn2.3xlarge, capped at the node's single
device; `tensor_bench.py` always uses one device regardless of instance size. Set
`NIXL_WT_INSTANCE_TYPE`, or all three of `NIXL_WT_NEURON_DEVICES`, `NIXL_WT_EFA_INTERFACES` and
`NIXL_WT_POD_MEMORY`, for a type not in the table.

## Run on Amazon EKS

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/micro-benchmarks/nixl-weight-transfer
./run.sh
```

The default run is the fanout workload's full sweep over LIBFABRIC/Neuron HBM (Task 1, above).
Override before `run.sh`: `NIXL_WT_WORKLOAD` (`fanout` or `tensors`), `NIXL_WT_SIZES_MIB` and
`NIXL_WT_CONCURRENCY` (fanout only, comma-separated), `NIXL_WT_REPS`, `NIXL_WT_MEM` (`neuron` or
`cpu`), `NIXL_WT_BACKEND` (`LIBFABRIC` or `UCX`), `NIXL_WT_DEADLINE_SECONDS` (default 1800s; the
full default fanout sweep on trn2.48xlarge takes about 35 minutes including the one-time venv
bootstrap).

The result file ends with the example's checks:

```json
  ...
  "checks": {
    "workload_ran": true,
    "efa_bytes_moved": true,
    "aggregate_bandwidth_positive": true,
    "data_verified": true,
    "scripts_match_checkout": true
  },
  ...
  "passed": true
```

(The tensors workload's checks are `batched_bandwidth_positive`, `per_tensor_bandwidth_positive`,
`batched_verified` and `per_tensor_verified` in place of the fanout-only pair above.)

| Check | What it shows |
|---|---|
| `workload_ran` | The benchmark python script exited 0 |
| `efa_bytes_moved` | The initiator pod's own EFA hardware counters (`hw_counters.sh`, summed over every interface the pod has) increased between before and after -- see "Task 1: Result" for why the target side's counters are not used for this |
| `aggregate_bandwidth_positive` / `batched_bandwidth_positive`, `per_tensor_bandwidth_positive` | Every measured GB/s figure is greater than 0 |
| `data_verified` / `batched_verified`, `per_tensor_verified` | The bytes read back after the transfer match the non-zero pattern the target wrote, not an untouched buffer |
| `scripts_match_checkout` | The pod ran the files of the checkout |

## Remove

`run.sh` deletes the Jobs, the Service and the ConfigMap when it ends. With `KEEP=1 ./run.sh` it
keeps them for inspection; remove them afterwards with:

```bash
kubectl delete -f kubernetes/nixl-weight-transfer.yaml
kubectl delete configmap nixl-weight-transfer-scripts
```

## Known limits

- **Every device's nixl agent needs a name unique across the whole pod, not just per role.**
  Naming every device's agent `"target"` or `"initiator"` works at concurrency 1 but silently
  collides at 2 and above (several device processes of the same role on the same pod claiming the
  identical agent name); `make_agent()` names each `f"{role}{device}"` instead.
- **The two pods' per-device connections can race the other pod's listener coming up**, since
  nothing synchronizes phase start across pods, only within one pod's own devices. Both sides
  retry (the initiator re-sends `fetch_remote_metadata`/`send_local_metadata` until the peer's
  metadata is visible; the target re-sends its descriptor notification every 2s rather than once),
  and the initiator runs one untimed priming transfer per device, per phase, before its timed
  repetitions, since the very first `initialize_xfer()` after a fresh connection can still
  intermittently return `NIXL_ERR_NOT_FOUND` even once both sides' metadata exchange has
  completed. `tensor_bench.py` has the same priming retry for its own single connection, needed
  for the same reason once both pods start within the same second (every earlier hand-run test
  with `kubectl exec` happened to start the target process first, which this example's Jobs do
  not guarantee).
- **Filling a large flat buffer with `torch`'s `.fill_()` is not free on Trainium 2**: the
  compiled kernel for `fill_()` (and similar ops) on a flat 1D `uint8` tensor needs roughly 8x the
  tensor's own byte size as compiler working memory, which exceeds a 24 GB per-core-pair HBM bank
  at 4 GiB (`neuronx-cc` reports "Needed 34,359,738,368 bytes (32 GB) vs. available
  25,769,803,776 bytes (24 GB)"); reshaping to 2D does not avoid it. Since only a small prefix is
  ever read back for verification, both `fanout_bench.py` and `tensor_bench.py` fill (and later
  compare) only that prefix, not the whole buffer.
- `run_example.py`'s `--pass-env` could not be used at all with a manifest that also has a Service
  (any override would make the whole `kubectl set env` call fail outright); fixed in
  `examples/common/run_example.py` as part of this example, since the override mechanism this
  README documents above is otherwise unusable.
- The optional UCX/TCP path (above) is wired through the same scripts and manifest but has not
  been re-measured on this cluster; treat its numbers as the earlier NIXL-MATRIX.md measurement's,
  not this example's own.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Containers | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-23 | 2.34.0 | trn2.48xlarge, 2 nodes, Capacity Block | Amazon EKS 1.36 | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:5e6ce20def3edaef4001a3c682e7d3544aa3c533dd9ed60a9ccd35d51c0f8170`) | Both workloads passed through the real Job pipeline; fanout's 16-device/4096 MiB aggregate was 384.9 GB/s (see "Task 1: Result" for the full table) | this PR |
