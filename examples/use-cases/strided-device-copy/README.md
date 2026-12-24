# Strided device-to-device copy_ on AWS Trainium2: does the normal SDK runtime write the wrong values?

This example is the control side of [issue #40](https://github.com/littlemex/awsome-aws-neuron/issues/40):
it checks whether the normal, full `torch-neuronx` SDK runtime ever writes the wrong values for a
strided device-to-device `copy_`. It does not reproduce or fix #40 itself -- the corruption #40
tracks was reported under `libtorch_neuronx_lite`, a different, lightweight Neuron runtime used by
an inference engine's weight-loading path, which is outside this repository and is not re-run here.

**Conclusion, in three lines:**

1. Under the normal, full `torch-neuronx` 2.14.3 SDK runtime (the one `pip install torch-neuronx` /
   the `public.ecr.aws/neuron/torch-neuronx` DLC installs), none of the 340 trials this example ran
   across its 5 execution modes wrote a wrong value: 0 mismatched elements, out of 206,608,340
   compared.
2. This exact access pattern -- `dst[:, col_start:col_start+col_width].copy_(src[src_offset_rows:src_offset_rows+rows, :])`,
   the shape a fused-QKV projection's column-range write takes -- is the one [issue #40](https://github.com/littlemex/awsome-aws-neuron/issues/40)
   reports as corrupted under `libtorch_neuronx_lite`. That runtime and its result are not part of
   this example; this example only establishes the normal-SDK-runtime side on real hardware, not a
   side-by-side comparison against `libtorch_neuronx_lite`'s own numbers.
3. No implicit CPU fallback happened in any mode: `torch_neuronx.get_fallback_ops()` returned an
   empty list after every one of the 340 trials. Whether `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1`
   changes anything is not established yet: on the last run the variable read `1` after
   `import torch_neuronx` in every mode, including the modes started without it (see "Verified environment").

## What this checks

`devcopy_test.py` builds 12 strided shapes x 5 seeds (60 trials) plus a 2-shape x 5-seed rows_only
control (10 trials: `col_start=0, col_width=total_cols`, i.e. a plain, non-strided full-row copy),
then runs every trial through 5 execution modes on a real Trainium2 chip and compares the device
result against the identical computation on CPU, element-by-element, in the stored `bfloat16` dtype
(copy_ does not round, so no tolerance is used):

| Mode | What it does |
| --- | --- |
| `normal` | The plain strided `copy_` call, in a subprocess with `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS` unset |
| `fallback_only` | The identical call, in a separate subprocess with `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1` set before that subprocess imports `torch_neuronx` (the variable is read at import time, so this can only differ from `normal` across a process boundary -- see the module docstring) |
| `workaround_contig_tmp` | Copies the source slice into a contiguous temporary tensor first, then writes that into the strided destination |
| `workaround_row_loop` | Writes one row at a time instead of the whole 2-D slice at once |
| `src_only_strided` | Strides the *read* side instead of the write side: `dst` is a fresh contiguous tensor, and a column slice of a larger `src` tensor is read into it |

`src_only_strided` has no rows_only control (there is nothing non-strided to compare it against), so
it runs 60 trials rather than 70; every other mode runs all 70.

| File | Purpose |
| --- | --- |
| `devcopy_test.py` | Builds the 70 (or 60) cases, runs all 5 modes on the real device, compares every element against the identical CPU computation, and writes the result |
| `run.sh` | Runs the Job on the current `kubectl` context and writes the result file |
| `kubernetes/strided-device-copy-job.yaml` | A Job that runs the script on one Trainium chip |

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- The node group advertises the `aws.amazon.com/neuron` resource (Neuron device plugin); the Job requests one device and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint.
- The container image already ships `torch` and `torch-neuronx`; the Job installs nothing else.
- With no Trainium node, the pod stays `Pending` and `run.sh` ends as not passed at its timeout; look at `kubectl describe pod -l job-name=strided-device-copy`.

## Reproduce

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/use-cases/strided-device-copy
./run.sh
NS_FLAG=(); [ -n "${NAMESPACE:-}" ] && NS_FLAG=(--namespace "$NAMESPACE")
[ -n "${KUBE_CONTEXT:-}" ] && NS_FLAG+=(--context "$KUBE_CONTEXT")
kubectl "${NS_FLAG[@]}" delete job strided-device-copy --ignore-not-found
kubectl "${NS_FLAG[@]}" delete configmap strided-device-copy-scripts --ignore-not-found
```

`run.sh` already deletes the Job and ConfigMap itself when it ends; the two `kubectl delete` lines
above are the same cleanup made explicit and idempotent, for the case where `KEEP=1 ./run.sh` was
used to leave them for inspection instead. `run.sh` writes `strided-device-copy-result.json` and the
full pod log to `$RESULT_DIR`.

### Options

| Option (`devcopy_test.py`) | Default | Meaning |
| --- | --- | --- |
| `--modes` | `normal,fallback_only,workaround_contig_tmp,workaround_row_loop,src_only_strided` | Comma-separated subset to run |
| `--result-file` | `/work/result.json` (or `$RL_RESULT_FILE`) | Where to write the JSON result |

## Result file

`result.json` holds, per mode, the device-sanity probe, the aggregate summary (trial count, element
count, mismatch count, whether any `get_fallback_ops()` call reported a CPU fallback), and
`n_bad_cases_detail`: every trial that actually mismatched, strided or rows_only alike (empty here,
on every mode).

| Check | What it verifies | Expected |
| --- | --- | --- |
| `ran_on_neuron_device` | Every mode's device-sanity probe tensor landed on, and round-tripped through, the `neuron:0` device (asserted in `device_sanity_check()`, not just recorded) | `true` |
| `rows_only_control_matches` | The non-strided rows_only control trials (where any requested mode ran them) had zero mismatches. Only present in `checks` when at least one requested mode actually ran a rows_only trial -- a subset run that skips every mode with a control cannot make this pass by having nothing to check | `true` (when present) |
| `all_elements_match` | Every trial, every mode, had zero mismatched elements | `true` |
| `no_cpu_fallback_ops_any_mode` | `torch_neuronx.get_fallback_ops()` returned empty after every trial of every mode -- no op silently ran on CPU instead of the device | `true` |
| `fallback_only_env_recorded_correctly` | The `fallback_only` mode's own subprocess actually had `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1` set, and no other mode's subprocess had it set | `true` |
| `scripts_match_checkout` | Added by `examples/common/run_example.py`: the script the pod ran hashes to the same SHA-256 as this checkout | `true` |

## Known limits

- This is a correctness check at a small scale (70 trials, up to a 2048x3072 tensor), not a
  throughput benchmark.
- Only `bfloat16` is tested; no other dtype.
- Only one Trainium2 chip at LNC2 (4 logical NeuronCores) is tested; other LNC settings and
  instance types are untried.
- This example does not include, re-run, or depend on `libtorch_neuronx_lite` (the runtime
  [issue #40](https://github.com/littlemex/awsome-aws-neuron/issues/40) tracks); it is not a
  reproduction of that runtime's own result, only an independent check of the normal SDK runtime on
  the same kind of access pattern.
- The installed `torch-neuronx` package ships an `nki_strided_copy_op.py` module -- a strided-copy-
  specific NKI kernel -- which this example's result is consistent with being the mechanism that
  makes this pattern correct here; this example does not itself inspect that kernel or prove it is
  what ran.

## Verified environment

The current version records the variable before `torch_neuronx` is imported and has not yet been run on hardware.

| Date | Neuron SDK | Instance | LNC | Orchestrator | Container image digest | Result | Verified in |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-24 | 2.34.0 | `trn2.48xlarge` node, 1 `aws.amazon.com/neuron` device requested (one chip) | LNC2 | Amazon EKS 1.36 | `public.ecr.aws/neuron/torch-neuronx@sha256:b348b5ff5df62eba946f671e7ffd298fd0fd5ae34862529208854aeb4b5a12a8` | 340/340 trials matched CPU exactly, 0 CPU-fallback ops in any mode, `passed: true`; in this version the `fallback_only` mode did not set `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS`, so it repeated the `normal` mode | commit `2be1221` (`tree_clean: true`) |
| 2026-12-24 | 2.34.0 | same | LNC2 | Amazon EKS 1.36 | same | 340/340 trials matched CPU exactly, 0 CPU-fallback ops in any mode, but `passed: false`: `fallback_only_env_recorded_correctly` read the variable after `import torch_neuronx`, where it was `1` in every mode, including the modes started without it | commit `bc0dba4` (`tree_clean: true`) |
