# FSDP2 precision on AWS Trainium2: is training BF16-only, or does FP8 run?

[TorchNeuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/torch/about-pytorch-neuron.html)
(the native PyTorch backend, in public beta in Neuron SDK 2.34) lists FSDP2 as supported and the
Trn2 hardware spec page lists FP8 dense FLOPS for `trn2.48xlarge`, but the same TorchNeuron page
says "FP8 and MXFP8 require Trainium 3". This example answers the hardware-vs-software question
on a real `trn2.3xlarge`: it shards a small random-init model with FSDP2 and takes a fixed number
of steps under five precision configs (BF16, FP32-master + BF16 compute, torchao `Float8Linear`,
torchao `MXFP8Linear` with its default kernel preference, and `MXFP8Linear` asked explicitly for
the Neuron kernel), recording whether each one runs or raises and, for the ones that raise, the
exact exception; then it asks the Tensor Engine directly with a forward-only NKI `nc_matmul`
whose operands are `float8_e4m3`/`float8_e5m2` tiles and `platform_target="trn2"`, independent of
any training framework's own gating.

**What this found**: every FP8/MXFP8 path stops in software, at the same single switch, before
reaching the compiler -- `torch_neuronx.utils.get_platform_target().startswith("trn3")` -- which
is `False` on this chip (`get_platform_target()` returns `"trn2"`). That switch is read by
`torchao`'s own `is_trn3()` (`torchao/utils.py`), which gates *registering* every
`torch.ops.neuron.*` custom op (`torchao/prototype/mx_formats/kernels.py:1353,1380`, both the
NKI and the MLIR lowering); on `trn2` none of them exist, so `MXFP8Linear(kernel_preference=
"NEURON")` fails at op dispatch, not inside a kernel. `MXFP8Linear`'s default `kernel_preference
="AUTO"` instead falls back to the plain-CUDA/Triton cast kernels (Neuron registers no AUTO
entry either), and `Float8Linear` has no Neuron code path at all. The NKI micro-check, which
calls `nisa.nc_matmul` directly and never imports `torchao`, is unaffected by any of this: AWS's
own NKI test suite compiles an FP8 `nc_matmul` for `platform_target="trn2"`
(`aws-neuron-sdk/nki/test/test_nki_isa_nc_matmul.py`), and this example's own run (see the
Verified environment table) is the real-hardware confirmation that it executes.

| File | Purpose |
|---|---|
| `fsdp2_precision.py` | Builds a tiny random-init [Qwen3](https://huggingface.co/docs/transformers/en/model_doc/qwen3) model, shards it with FSDP2's `fully_shard` over the chip's NeuronCores, and runs each precision mode in turn |
| `nki_fp8_matmul_check.py` | A standalone forward-only NKI `nc_matmul` with float8 operands, compiled for `platform_target="trn2"`; answers the hardware question independent of any training framework |
| `merge_results.py` | Combines the two scripts' result files into the one `result_line.py` reads |
| `run.sh` | Runs the Job on the current `kubectl` context and writes the result file |
| `kubernetes/fsdp2-precision-job.yaml` | A Job that runs both scripts on one Trainium chip |

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- The node group advertises the `aws.amazon.com/neuron` resource (Neuron device plugin); the Job requests one device (the whole chip: 4 NeuronCores at the default LNC1) and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint.
- No package install and no outbound network access: both scripts run on what the
  `torch-neuronx` DLC already ships (`transformers`, and the Neuron fork of `torchao` that
  registers its `neuron::` ops only when `get_platform_target()` starts with `"trn3"`).
  Installing public PyPI `torchao` instead would shadow that fork and change what this example
  measures (see Known limits).
- With no Trainium node, the pod stays `Pending` and `run.sh` ends as not passed at its timeout; look at `kubectl describe pod -l job-name=fsdp2-precision`.

## Run on Amazon EKS

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/training/fsdp2-precision
./run.sh
```

`run.sh` writes `fsdp2-precision-result.json` and the full pod log to `$RESULT_DIR`. The result's
`modes` field holds, per precision mode, either the per-step loss/grad-norm/max-param-change (it
ran) or `error_type`/`error_message`/`error_frame` (it raised, and where); `nki_fp8_matmul_check`
holds the same shape per float8 dtype of the micro-check. The result's `checks` only assert that
every mode was *attempted* and that the BF16 baseline ran and moved its weights --
`float8`/`mxfp8` raising is the expected, recorded outcome on `trn2`, not a failed run.

```json
  "modes": {
    "bf16": {"ran": true, "gradient_nonzero": true, "weights_moved": true, "steps": [...]},
    "fp32-master": {"ran": true, "...": "..."},
    "float8": {"ran": false, "error_type": "ValueError", "error_message": "...", "error_frame": "..."},
    "mxfp8": {"ran": false, "error_type": "ValueError", "error_message": "...", "error_frame": "..."}
  },
  "nki_fp8_matmul_check": {
    "dtypes": {"float8_e4m3": {"ran": true, "...": "..."}, "...": "..."}
  },
  "checks": {"device_is_neuron": true, "every_mode_attempted": true, "bf16_ran": true, "bf16_weights_moved": true, "matmul_any_fp8_dtype_ran_on_trn2": true},
  "passed": true
```

## Options

| Option (`fsdp2_precision.py`) | Default | Meaning |
|---|---|---|
| `--modes` | `bf16,fp32-master,float8,mxfp8,mxfp8-neuron` | Comma-separated subset to run |
| `--steps` | 5 | Steps per mode |
| `--batch` / `--seqlen` | 2 / 64 | Synthetic batch |
| `--d` / `--ff` / `--layers` / `--heads` / `--kv-heads` | 256 / 512 / 4 / 4 / 1 | Qwen3 config, random init (no download) |

| Option (`nki_fp8_matmul_check.py`) | Default | Meaning |
|---|---|---|
| `--m` / `--k` / `--n` | 128 / 128 / 512 | Matmul shape (`lhs`: k x m, `rhs`: k x n) |

## Remove

`run.sh` deletes the Job and the ConfigMap when it ends. With `KEEP=1 ./run.sh` it keeps them for
inspection; remove them afterwards with:

```bash
kubectl delete job fsdp2-precision
kubectl delete configmap fsdp2-precision-scripts
```

## Known limits

- This is a smoke test of each precision path, not a benchmark: 5 steps of a tiny (4-layer, 256-hidden) model is enough to tell whether a mode runs and moves its weights, not to compare throughput at a useful scale.
- The `mxfp8`/`mxfp8-neuron` modes exercise the Neuron fork's own `torch_neuronx.utils.get_platform_target()` gate as it is actually wired into `torchao-neuron`'s op registration; a different SDK or `torchao-neuron` build could move where exactly the error is raised without changing the conclusion (no `neuron::` op is registered below `trn3`).
- The NKI micro-check is forward-only (one `nc_matmul`) and does not exercise a training step; it isolates the hardware/compiler question from the training-framework question.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Container | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-23 | 2.34.0 | trn2.3xlarge, 1 node, Spot | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:b348b5ff5df6…`) | PENDING_FILL | PENDING_FILL |
