# Repro: uneven `all_to_all_single` on a 2-rank `neuron` group

`torch.distributed.all_to_all_single` with uneven splits fails on a 2-rank process group of the TorchNeuron backend, in two ways:

1. Any input with more than one dimension fails before the collective: `copy_(): source shape [1, 4] is not broadcastable to destination shape [1]`.
2. A 1-D input fails when the two ranks' largest send chunks differ: the collective fails at execution (`NRT Execution error occurred on Neuron for operation=alltoall`), or the copy out of the padded buffer fails.

Even splits pass, and 4-rank groups (which use the NKI `all_to_all_v` kernel) pass with uneven 2-D splits.

## Environment

| Item | Value |
|---|---|
| Instance | trn2.3xlarge (1 Trainium2 device, LNC=2) |
| Container | `public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` |
| torch / torch-neuronx | 2.14.0 / 2.14.3.1.4+c2c6277 (Neuron SDK 2.34.0) |

## Run

On a Kubernetes cluster with a Trainium node:

```bash
kubectl create configmap repro-alltoall-uneven-2rank --from-file=alltoall_uneven_2rank.py
kubectl apply -f job.yaml
kubectl wait --for=condition=complete job/repro-alltoall-uneven-2rank --timeout=30m
kubectl logs job/repro-alltoall-uneven-2rank
```

On the instance itself, inside the container: `NEURON_RT_VISIBLE_CORES=0-1 torchrun --nproc-per-node 2 alltoall_uneven_2rank.py`.

## Observed output

`S[r][j]` in the script is the number of rows rank `r` sends to rank `j`.

```text
[PASS] rank 0: even 2-D (control): send [2, 2] recv [2, 2]
[PASS] rank 1: even 2-D (control): send [2, 2] recv [2, 2]
Warning: alltoall_base: uneven splits on a 2-rank group cannot use the NKI all_to_all_v kernel (supported group sizes: 4, 8, 16, or multiples of 32); using the padded even all-to-all fallback. The fallback is only correct when every rank's largest send chunk has the same size, e.g. the permute_tensor pattern.
[FAIL] rank 0: uneven 2-D, equal largest chunk: RuntimeError: copy_(): source shape [1, 4] is not broadcastable to destination shape [1]
[FAIL] rank 1: uneven 2-D, equal largest chunk: RuntimeError: copy_(): source shape [1, 4] is not broadcastable to destination shape [1]
[PASS] rank 0: uneven 1-D, equal largest chunk: send [1, 2] recv [1, 1]
[PASS] rank 1: uneven 1-D, equal largest chunk: send [1, 2] recv [2, 2]
[FAIL] rank 0: uneven 1-D, largest chunk 1 vs 2: RuntimeError: NRT Execution error occurred on Neuron for operation=alltoall
[FAIL] rank 1: uneven 1-D, largest chunk 1 vs 2: RuntimeError: NRT Execution error occurred on Neuron for operation=alltoall
[FAIL] rank 0: uneven 1-D, largest chunk 2 vs 3: RuntimeError: copy_(): source shape [2] is not broadcastable to destination shape [3]
[FAIL] rank 1: uneven 1-D, largest chunk 2 vs 3: RuntimeError: NRT Execution error occurred on Neuron for operation=alltoall
```

## Where it comes from

In `NeuronBackend::alltoall_base` (`torch_neuronx/csrc/distributed/NeuronBackend.cpp` at c2c6277), a 2-rank group with uneven splits takes the padded even all-to-all fallback:

- `padded_input` and `padded_output` are allocated as `torch::zeros({group_size * max_in_size}, ...)`, one dimension only. The trailing dimensions of the input (`input_tensor.sizes()[1:]`) are dropped, so copying a `(rows, 4)` chunk into a slot fails. This is failure 1.
- `max_in_size` is the largest of the calling rank's own `input_split_sizes`. Each rank pads its chunks to its own value and uses it as the receive stride, so the even all-to-all runs with a different chunk size on each rank when the ranks' largest chunks differ. This is failure 2, which the warning above describes as a limitation.

A fix needs the padded buffers to keep the trailing dimensions, and a chunk size that is the same on every rank. On 2 ranks, `max(S[0][1], S[1][0])` (the off-diagonal entries, with the self chunk copied locally) is known to both ranks without another collective; in general it needs an all-reduce of the maximum.
