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
- The node group advertises the `aws.amazon.com/neuron` resource (Neuron device plugin); the Job requests one device (the whole chip: 4 logical NeuronCores at the default LNC2, confirmed with `neuron-ls` -- trn2.3xlarge's 8 physical NeuronCores pair up into 4 under LNC2; LNC1 would give 8) and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint.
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

## Does a different scale configuration let `float8` training run?

`torch_neuronx`'s rejection message names configurations it did not try -- "Use float32
tensorwise or rowwise scales, or float8_e8m0fnu MXFP8 scales" -- so `scale_config_probe.py`
tried the ones it names: `torchao`'s `rowwise` and `rowwise_with_gw_hp` recipes, `torch._scaled_mm`
called directly with explicit `float32` tensorwise/rowwise scales, and the FSDP2-wrapped case
side by side with the same unwrapped case, each with `TorchDispatchMode` recording every
dispatched op's real dtype/shape/device. It is a standalone investigation script, run manually
(not wired into `run.sh`'s automated Job):

```bash
python3 scale_config_probe.py --result-file /work/scale-probe.json --profile \
    --profile-root /work/scale-probe-profile --capture-plan /work/scale-probe-profile/plan.json
python3 scale_config_probe.py --result-file /work/scale-probe.json \
    --capture-only --capture-plan /work/scale-probe-profile/plan.json
```

**No scale configuration changes the outcome.** `torch._scaled_mm(float8_e4m3fn, ...)` is
rejected the same way under both `tensorwise` and `rowwise` scales; only `float8_e5m2` (not
`float8_e4m3fn`) reaches a real forward on this chip, but `.backward()` on that raw call then
raises `RuntimeError: derivative for aten::_scaled_mm is not implemented` -- expected, since
PyTorch's own `tools/autograd/derivatives.yaml` has no entry for `_scaled_mm` on any backend;
`torchao`'s `Float8Linear` works around this with its own `torch.autograd.Function`, not by
relying on autograd finding a formula for the raw op.

Running the real training entry point -- `Float8LinearConfig.from_recipe_name()` for
`tensorwise`/`rowwise`/`rowwise_with_gw_hp` -- on a bare top-level `nn.Linear` appeared to
"run" for every recipe, with no exception and real loss/gradient/weight-change numbers. That
result turned out to be a methodological artifact of testing on a *bare* `nn.Linear`, not a
real pass on this chip: `convert_to_float8_training(model, config=...)` replaces `model`'s
*child* modules, and a top-level `nn.Linear` passed directly as `model` has no children for it
to replace, so the module silently stayed a plain `nn.Linear` the entire time. `TorchDispatchMode`
confirms this directly -- the dispatched ops for that "successful" step are exactly
`aten.linear`/`aten.linear_backward` (an ordinary high-precision linear and its backward), with
no scale computation (`abs`/`max`/`clamp`/`reciprocal`/`mul`) and no fp8-named op anywhere in the
trace. (Blocking `torch_neuronx`'s CPU-fallback-for-unimplemented-ops mechanism with
`TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1` -- the leading alternative hypothesis, since
unsupported ops fall back to CPU by default on this platform -- changed nothing either: the same
plain `aten.linear` ops ran the same way whether or not the fallback was blocked, which is exactly
what "never converted to `Float8Linear`" predicts and "silently ran on the CPU" does not, since a
genuinely-blocked CPU fallback would have turned a real fp8 op into a hard error instead.)

Rerunning the same default (`tensorwise`) config on a model that *does* have a real child
`nn.Linear` to convert -- `nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64))`, once with FSDP2's
`fully_shard` and once without -- reproduces the conversion for real: `TorchDispatchMode` shows
the genuine dynamic-scaling ops (`abs`/`max`/`clamp`/`reciprocal`/`mul`/`_to_copy` to cast to
`float8_e4m3fn`) running before the **same** `NotImplementedError` as the main `float8` mode, in
**both** the FSDP2 and the no-FSDP2 case, with an identical error message. **FSDP2 is not the
cause**: the rejection is unconditional on this chip, with or without FSDP2's wrapping -- it never
reaches a point where a DTensor-wrapped scale's shape could matter, because `torch._scaled_mm`'s
own Python-level dtype check (`torch_neuronx/utils.py`'s `is_float8_e4m3fn_supported()`, gating
`torch_neuronx/python_ops/scaled_mm.py`'s decomposition) rejects the dtype before any op reaches
that stage, in both cases.

**The one escape hatch the rejection message itself implies also does not reach a real fp8
matmul, for a different reason.** `probe_scaled_mm()` above and the SDK 2.34.0 release notes both
show `torch._scaled_mm(float8_e5m2, ...)` -- unlike `float8_e4m3fn` -- reaches a real forward on
this chip. So `probe_fsdp2_vs_no_fsdp2()` also builds a `Float8LinearConfig` whose
`cast_config_input`/`cast_config_weight`/`cast_config_grad_output` *all* target
`torch.float8_e5m2` explicitly (still `DYNAMIC`/`TENSORWISE`), and runs one real training step of
the same genuinely-converted `nn.Sequential` model with it: without FSDP2, without FSDP2 with
`TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1` (CPU fallback blocked), and with FSDP2. All
three *ran* -- no exception, real nonzero `grad_norm`, real weight movement -- and
`TorchDispatchMode` shows the genuine dynamic-scaling ops (`abs`/`max`/`clamp`/`reciprocal`/
`mul`/`_to_copy`) executing for real, identically to the `float8_e4m3fn` case above. But a direct
check of every `aten.mm`/`addmm`/`linear` call's actual argument dtype (not just the fp8-hint-
filtered capture, which recorded zero matches here because `aten.mm.default`'s name does not
contain "scaled_mm"/"fp8"/"mx") shows the real matmul itself runs on plain `torch.bfloat16`
operands, never on the `float8_e5m2`-cast tensors the scaling ops just produced. **Even with every
`CastConfig` forced to `float8_e5m2`, `torchao`'s `Float8Linear` computes real quantization
statistics but still performs the actual multiply in bf16 on this chip -- the "ran" result is not
evidence of an fp8 matmul.** (The profiled NEFF for this case's instruction-level check also shows
`matmul_instruction_count: 0` -- consistent with this: the single NEFF the capture-plan heuristic
picked as "newest" was not the one containing the `mm`, most likely an optimizer-step NEFF with no
matmul of its own; the direct dispatch-level dtype check above is the one unambiguous answer, not
the instruction-level count for this specific case.) This matches, rather than just correlates
with, what `torch_neuronx`'s own decomposition of `aten._scaled_mm` does for every tensorwise or
rowwise recipe -- see below.

**Primary source: `torch_neuronx` itself documents and implements this routing, independent of
anything this example measured empirically.** `torch_neuronx`'s decomposition of
`aten._scaled_mm`/`aten._scaled_mm_v2` carries its own routing table as a code comment, naming
exactly two paths by scale dtype/kind
([`decompositions.py#L13476-L13482`](https://github.com/aws-neuron/torch-neuronx/blob/b3b0a823a6c4a0d33c3c01c425f38818b25a266d/torch_neuronx/neuron_dynamo_backend/decompositions.py#L13476-L13482)):
tensorwise or rowwise with a `float32` scale goes to `_scaled_mm_tensorwise_rowwise` ("f32 matmul,
then the scales"); MXFP8 (`BlockWise1x32`, `float8_e8m0fnu` scale) goes to `_lower_mxfp8`, which
emits `neuron::mxfp8_scaled_mm` (lowered to the `block_scaled_dot` custom call). The tensorwise/
rowwise path's own implementation makes the "f32 matmul" in that comment literal, not
approximate:
[`decompositions.py#L13518`](https://github.com/aws-neuron/torch-neuronx/blob/b3b0a823a6c4a0d33c3c01c425f38818b25a266d/torch_neuronx/neuron_dynamo_backend/decompositions.py#L13518)
is `out_tmp = mat1.to(torch.float32) @ mat2.to(torch.float32)` -- both fp8 operands are cast up to
`float32` *before* the `@`, and only the scaling (`* scale_a * scale_b`) happens afterward, on the
already-float32 product. This is unconditional for every tensorwise/rowwise recipe, by
construction, independent of which dtype (`float8_e4m3fn` or `float8_e5m2`) or granularity is
used, and independent of `torchao`, FSDP2, or anything else built on top of it -- it is simply not
a code path that can reach the Tensor Engine in fp8. `_lower_mxfp8` is the one path in this file
that does hand fp8-dtyped tensors to a real Neuron matmul op, and it is reachable only when
`torchao-neuron`'s own `is_trn3()` gate registers it (this example's `mxfp8-neuron` mode; trn3
only).

**Conclusion.** On trn2, there is no route from PyTorch's `torch._scaled_mm`/`torchao.float8`
down to a real fp8 matmul on the Tensor Engine: the tensorwise/rowwise recipes this example and
`scale_config_probe.py` tried (`float8_e4m3fn` and `float8_e5m2`, every granularity and `CastConfig`
override tried, with and without FSDP2) all decompose to a `float32` matmul by
`torch_neuronx`'s own unconditional design, and MXFP8 is gated to trn3. The only way this chip
actually multiplies in fp8 is the NKI path this example's own `nki_fp8_matmul_check.py` uses
directly: a hand-written kernel with `nl.float8_e4m3`/`float8_e5m2` operands, confirmed at the
instruction level (`fp8e4`/`fp8e5` `src1_dtype`/`src2_dtype` on the compiled `MATMUL`).

## Known limits

- This is a smoke test of each precision path, not a benchmark: 5 steps of a tiny (4-layer, 256-hidden) model is enough to tell whether a mode runs and moves its weights, not to compare throughput at a useful scale.
- On trn2, PyTorch's `torch._scaled_mm`/`torchao.float8` has no route to a real fp8 matmul on the
  Tensor Engine: `torch_neuronx`'s own decomposition routes every tensorwise/rowwise recipe to an
  unconditional `float32` matmul (both operands upcast before the `@`), and routes MXFP8 to the
  one path that does hand fp8 tensors to a real Neuron matmul op, but that path is gated to trn3 --
  see "Does a different scale configuration let `float8` training run?" above for the primary
  source. This example's `float8` mode raises (`is_float8_e4m3fn_supported()` returns `False` on
  trn1/trn2, so `torch._scaled_mm` declines before reaching that decomposition at all); the
  configurations this example and `scale_config_probe.py` tried on top of it (`rowwise`,
  `rowwise_with_gw_hp`, explicit `float32` tensorwise/rowwise scales, an all-`float8_e5m2`
  `CastConfig` override, with and without FSDP2, and with the CPU-fallback mechanism blocked)
  either hit that identical rejection or (the `float8_e5m2` override, which does pass the dtype
  check) run without raising while still never dispatching the real multiply in fp8 -- consistent
  with, not contradicting, the unconditional `float32`-matmul routing above. The only way this
  chip multiplies in fp8 today is the NKI path (`nl.float8_e4m3`/`float8_e5m2`, this example's own
  `nki_fp8_matmul_check.py`), not anything reachable from `torch._scaled_mm`.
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
| 2026-12-24 | 2.34.0 | trn2.3xlarge, 1 node, Capacity Block, LNC2 (4 ranks; confirmed with `neuron-ls` and `$NEURON_LOGICAL_NC_CONFIG`, both `2` -- trn2.3xlarge's 8 physical NeuronCores pair up into 4 logical ones under the default LNC2, not LNC1, which would give 8) | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:b348b5ff5df6…`) | `bf16`/`fp32-master` ran; `float8`/`mxfp8`/`mxfp8-neuron` each raised as described above; NKI check ran `float8_e4m3`/`float8_e5m2` with instruction-level `src1_dtype`/`src2_dtype` of `fp8e4`/`fp8e5`, `float8_e4m3fn` rejected pre-compile | commit `86bef05` |
| 2026-12-24 | 2.34.0 | same node/instance as above (re-confirmed LNC2 via `neuron-ls`) | Amazon EKS 1.36 | same image as above | `scale_config_probe.py` follow-up: `rowwise`/`rowwise_with_gw_hp` recipes and explicit `float32` tensorwise/rowwise `torch._scaled_mm` scales all hit the identical rejection as the default config; the FSDP2-wrapped and no-FSDP2 cases of the same model+config raise the identical `NotImplementedError` (FSDP2 is not the cause); `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1` changes nothing (no CPU fallback was involved) | commit `d20e361` |
| 2026-12-24 | 2.34.0 | same node/instance as above, no new nodegroup -- a same-day Spot-capacity attempt (`trn2.3xlarge`, SPOT, the cluster's two existing AZs, the only ones AWS's own `get-spot-placement-scores` scored for this instance type) hit `UnfulfillableCapacity` 17 times over 33 minutes across both AZs and was deleted (confirmed gone, zero instances ever billed) | Amazon EKS 1.36 | same image as above | `scale_config_probe.py`'s `probe_fsdp2_vs_no_fsdp2()` extended: a `Float8LinearConfig` whose `cast_config_input`/`cast_config_weight`/`cast_config_grad_output` all target `torch.float8_e5m2` (the one dtype `probe_scaled_mm()` shows `torch._scaled_mm` accepts a forward call for) runs without raising, without FSDP2, with FSDP2, and with the CPU-fallback mechanism blocked -- but a direct per-op dtype check of every `aten.mm`/`addmm`/`linear` call shows the actual multiply runs on plain `torch.bfloat16` operands, never on the `float8_e5m2`-cast tensors the real scaling ops produced: this configuration still never dispatches a real fp8 matmul | this commit |
