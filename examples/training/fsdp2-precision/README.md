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
whose operands are `float8_e4m3`/`float8_e4m3fn`/`float8_e5m2` tiles, independent of any training
framework's own gating.

This example's two scripts, and the way they are written, follow AWS's own
[`neuron-agentic-development`](https://github.com/aws-neuron/neuron-agentic-development)
skills (`@dfdd033`, matching Neuron SDK 2.34): `neuron-nki-docs` and `neuron-nki-writing` for the
NKI micro-check's dtype coverage and its casting/execution idioms, and `neuron-nki-profiling` +
`neuron-nki-profile-querying` + `neuron-explorer-profile-schema` for the instruction-level FP8
evidence described below.

**What this found**: `bf16` and `fp32-master` run. The three FP8/MXFP8 training paths each stop
at a *different* layer, not the one single switch an earlier reading of the source predicted:

- `Float8Linear` (`float8`) reaches `torch._scaled_mm` and raises there --
  `NotImplementedError: torch._scaled_mm on Neuron does not support this tensorwise or rowwise
  configuration (an unsupported fp8 dtype, out_dtype, scale dtype, or scale shape). Use float32
  tensorwise or rowwise scales, or float8_e8m0fnu MXFP8 scales.` -- from
  `torch_neuronx/python_ops/torch_mlir/ops/linear_algebra.py`. This is `torch_neuronx`'s *own*
  native lowering of `aten::_scaled_mm` rejecting the specific scale configuration torchao's
  `Float8Linear` uses, not `torchao-neuron`'s `is_trn3()` gate -- i.e. Neuron has a real,
  non-fallback `_scaled_mm` kernel, but torchao's default config isn't one it accepts.
- `MXFP8Linear(kernel_preference="AUTO")` (`mxfp8`) raises `AssertionError: needs triton` from
  `torchao/prototype/mx_formats/kernels.py`'s `triton_to_mxfp8_dim0` -- `AUTO` falls back to a
  CUDA/Triton cast kernel that is a stub on Neuron.
  `MXFP8Linear(kernel_preference="NEURON")` (`mxfp8-neuron`) instead raises
  `AttributeError: '_OpNamespace' 'neuron' object has no attribute
  'fused_quantize_mx_scaled_mm_nki'` -- this *is* the
  `is_trn3()` gate: `torchao-neuron`'s `kernels.py:1353,1380` only registers
  `torch.ops.neuron.fused_quantize_mx_scaled_mm[_nki]` when
  `torch_neuronx.utils.get_platform_target().startswith("trn3")`, which is `False` on this chip
  (it returns `"trn2"`). `neuron-agentic-development`'s own
  `neuron-nki-mxfp8-matmul-config-tuning` skill documents this as "Trn3, which MXFP8 needs" --
  trying it on trn2 and recording the error is the expected outcome, not a bug to fix.

The NKI micro-check, which calls `nisa.nc_matmul` directly and never imports `torchao`, is
unaffected by any of the above, and tests two dtypes that are easy to conflate: `nl.float8_e4m3`
is Trainium's own native E4M3 encoding (range +/-240); `nl.float8_e4m3fn` is the OCP-standard
E4M3FN (range +/-448). `nc_matmul`'s own API doc (`neuron-nki-docs`'s `api-nki-isa-tensor.md`)
lists `float8_e4m3`/`float8_e5m2` as basic-mode inputs on this chip (NeuronCore-v3/gen3) without
restriction, and adds `float8_e4m3fn` only "Starting NeuronCore-v4" (trn3) -- so
`float8_e4m3`/`float8_e5m2` are expected to run and `float8_e4m3fn` is expected to fail here.
This is not just a doc claim: a real, public trn2.48xlarge production inference kernel uses
`nl.float8_e4m3` directly in `nisa.nc_matmul(..., perf_mode=double_row)`
([`moe_ep_nki.py#L90,L405-L407`](https://github.com/uw-syfi/merlin/blob/b398747/merlin/serving/ergo/neuron/ops/moe_ep_nki.py#L90)),
and AWS's own NKI ISA test suite compiles an FP8 `nc_matmul` targeting trn2
(`aws-neuron-sdk/nki/test/test_nki_isa_nc_matmul.py`). With `--profile`, this example goes
one level below that: `neuron-explorer`'s `Instruction` parquet table's `src1_dtype`/
`src2_dtype` columns are "decoded from [the] instruction's ISA representation" of the *compiled*
MATMUL instruction, per `neuron-explorer view --show-profile-schema` -- the dtype the Tensor
Engine's instruction encoding itself says it multiplied in, not a framework- or compiler-IR-level
claim. On the real run (see Verified environment), this instruction-level check confirmed the
conclusion at the lowest layer this example reaches:

| dtype tested | `nc_matmul` ran | MATMUL instructions | `src1_dtype` / `src2_dtype` |
|---|---|---|---|
| `nl.float8_e4m3` (Trainium-native) | yes | 2 | `fp8e4` / `fp8e4` |
| `nl.float8_e5m2` | yes | 2 | `fp8e5` / `fp8e5` |
| `float8_e4m3fn` (OCP) | no -- `AssertionError` before compilation | -- | -- |

So the chain of evidence for `trn2`'s own FP8 matmul, independent of any training framework,
goes: NKI compiles and runs it (`nc_matmul` executes on real hardware) -> the compiled NEFF's own
MATMUL instruction, read back out of `neuron-explorer`'s `Instruction` table, is itself encoded
with `src1_dtype`/`src2_dtype` of `fp8e4`/`fp8e5` -- not promoted to `bf16`/`fp32` anywhere in the
pipeline. Put together with the "What this found" findings above, the answer to this example's
opening question is: the `trn2` chip itself multiplies in Trainium-format FP8 (confirmed down to
the instruction encoding) -- the training paths this example tested (`torch_neuronx`'s
`_scaled_mm`, torchao's `Float8Linear`/`MXFP8Linear`, Neuron's `MXFP8` kernel) each stop in
software, at three different layers, before they would reach that same hardware capability.

| File | Purpose |
|---|---|
| `fsdp2_precision.py` | Builds a tiny random-init [Qwen3](https://huggingface.co/docs/transformers/en/model_doc/qwen3) model, shards it with FSDP2's `fully_shard` over the chip's NeuronCores, and runs each precision mode in turn; captures two layers of fp8-dispatch evidence (a `TorchDispatchMode` and `torch_neuronx`'s own C++ dispatch-debug log) |
| `nki_fp8_matmul_check.py` | A standalone forward-only NKI `nc_matmul` with float8 operands; answers the hardware question independent of any training framework. With `--profile`, also captures an NTFF per dtype and reads the compiled MATMUL instruction's own dtype out of `neuron-explorer`'s `Instruction` parquet table |
| `merge_results.py` | Combines the two scripts' result files into the one `result_line.py` reads |
| `run.sh` | Runs the Job on the current `kubectl` context and writes the result file |
| `kubernetes/fsdp2-precision-job.yaml` | A Job that runs both scripts on one Trainium chip |

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- The node group advertises the `aws.amazon.com/neuron` resource (Neuron device plugin); the Job requests one device (the whole chip: 4 NeuronCores at the default LNC1) and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint.
- The Job installs `transformers` (pinned, matching the sibling `grpo-*` examples) and
  `pandas`/`pyarrow` (to read `neuron-explorer`'s parquet output) at startup. It does **not**
  install `torchao`: the `torch-neuronx` DLC already ships the Neuron fork of it, which registers
  its `neuron::` ops only when `get_platform_target()` starts with `"trn3"`; installing public
  PyPI `torchao` instead would shadow that fork and change what this example measures (see Known
  limits). `neuron-explorer` (used by `--profile`) ships in the same DLC.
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
    "bf16": {"ran": true, "gradient_nonzero": true, "weights_moved": true, "steps": [...],
             "fp8_op_dispatched": false, "dispatch_debug_evidence": {"...": "..."}},
    "fp32-master": {"ran": true, "...": "..."},
    "float8": {"ran": false, "error_type": "NotImplementedError", "error_message": "...", "traceback_tail": "..."},
    "mxfp8": {"ran": false, "error_type": "AssertionError", "error_message": "needs triton"},
    "mxfp8-neuron": {"ran": false, "error_type": "AttributeError", "error_message": "..."}
  },
  "nki_fp8_matmul_check": {
    "dtypes": {"float8_e4m3": {"ran": "...", "instruction_level_evidence": {"profiled": true, "src1_src2_dtype_counts": [...]}}, "...": "..."}
  },
  "checks": {"device_is_neuron": true, "every_mode_attempted": true, "bf16_ran": true, "bf16_weights_moved": true,
             "fp8_dispatch_capture_negative_control_clean": true, "matmul_any_fp8_dtype_ran_on_trn2": "..."},
  "passed": "..."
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
| `--profile` | off | Also capture an NTFF per successful dtype and read the MATMUL instruction's own `src1_dtype`/`src2_dtype` out of `neuron-explorer`'s `Instruction` parquet table (`neuron-nki-profiling`/`neuron-nki-profile-querying`) |
| `--profile-root` | `/work/nki-profile` | Where the per-dtype NEFF/NTFF/parquet artifacts of `--profile` are written |

## Remove

`run.sh` deletes the Job and the ConfigMap when it ends. With `KEEP=1 ./run.sh` it keeps them for
inspection; remove them afterwards with:

```bash
kubectl delete job fsdp2-precision
kubectl delete configmap fsdp2-precision-scripts
```

## Known limits

- This is a smoke test of each precision path, not a benchmark: 5 steps of a tiny (4-layer, 256-hidden) model is enough to tell whether a mode runs and moves its weights, not to compare throughput at a useful scale.
- `float8`'s failure is `torch_neuronx`'s own `_scaled_mm` lowering rejecting torchao's default
  scale configuration, not the `is_trn3()` gate; a different scale configuration (the error
  message suggests `float32` tensorwise/rowwise scales, or `float8_e8m0fnu` MXFP8 scales) might
  run on this chip, and that is a natural follow-up this example does not explore.
- `mxfp8-neuron`'s failure is the `is_trn3()` gate as wired into `torchao-neuron`'s op
  registration; a different SDK or `torchao-neuron` build could move exactly where the error is
  raised without changing the conclusion (no `neuron::` op is registered below `trn3`).
- The NKI micro-check is forward-only (one `nc_matmul`) and does not exercise a training step; it isolates the hardware/compiler question from the training-framework question.
- `--profile`'s instruction-level evidence depends on `neuron-explorer capture`/`view` and the
  `Instruction` table's `src1_dtype`/`src2_dtype` columns existing in the installed
  `neuron-explorer` version's schema; if any step of that pipeline fails, the result records
  `"profiled": false` and why, rather than silently omitting the evidence. On the installed
  `neuron-explorer 2.34.0.2101-9cbe448`, getting this to produce rows took three real-hardware
  fixes beyond the basic capture/ingest call: `neuron-explorer capture` cannot run in the same
  process as the matmul itself (that process's own NKI session holds all 4 logical NeuronCores
  until it exits), so this is two processes (`--profile` then `--capture-only`), not one;
  `--profile-nth-exec` must be `2`, not `1` (profiling the first/warmup execution ingests with
  no error but produces no rows); and this version shards the `Instruction` table into
  `Instruction_<N>.parquet` files rather than a single `Instruction.parquet`.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Container | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-24 | 2.34.0 | trn2.3xlarge, 1 node, Capacity Block, LNC1 (4 ranks) | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:b348b5ff5df6…`) | `bf16`/`fp32-master` ran; `float8`/`mxfp8`/`mxfp8-neuron` each raised as described above; NKI check ran `float8_e4m3`/`float8_e5m2` with instruction-level `src1_dtype`/`src2_dtype` of `fp8e4`/`fp8e5`, `float8_e4m3fn` rejected pre-compile | commit `86bef05` |
