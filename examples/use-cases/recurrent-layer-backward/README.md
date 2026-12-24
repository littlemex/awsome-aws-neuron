# Hybrid-model recurrent-layer backward on AWS Trainium2: does it compile and converge?

**Conclusion, in three lines:**

1. Both halves of a hybrid model's recurrent-layer training gap run on `trn2`, via plain PyTorch
   autograd with no NKI custom op, no Triton, and no `fla` kernel: Mamba2 SSD's chunked scan
   (`mamba2_ssd_bwd.py`) and Gated DeltaNet's chunk and recurrent scans (`gdn_bwd.py`). Each trains a
   tiny 2-layer LM on device and, from an identical initial state dict, on CPU, and this example
   checks that both runs converge and stay close to each other.
2. `torch.linalg.solve_triangular` (the batched triangular solve Gated DeltaNet's chunk kernel uses)
   compiled and ran without any workaround on this chip; the source's own alternative branch
   (forward substitution) was never needed on the real run recorded below.
3. No implicit CPU fallback happened in any configuration:
   `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1` (which restricts the framework's own
   automatic CPU fallback to only ops that have no Neuron implementation at all, narrower than
   whatever fallback policy applies when the variable is unset) was set for the whole Job, and
   `torch_neuronx.get_fallback_ops()` reported zero CPU-fallback ops after every device run of every
   configuration -- a tensor's `.device.type` staying `neuron` is not checked as proof of this,
   since a CPU-fallback op can copy its result back onto a device tensor without ever moving the
   parameter tensor itself.

## What this checks

Both scripts follow the same pattern: wrap a verbatim-copied scan function in a minimal 2-layer
language model, train it on a fixed synthetic periodic-token sequence (so there is a learnable
target without needing a dataset), once on device `neuron` and once on `cpu` from the identical
initial weights, and compare the two loss trajectories step by step.

| Script | Scan under test | Source | Sequence lengths | Steps |
| --- | --- | --- | --- | --- |
| `mamba2_ssd_bwd.py` | Mamba2 SSD chunked scan (`chunked_ssd_scan`) | [`littlemex/vllm-neuron`](https://github.com/littlemex/vllm-neuron) `@b794a079`, `vllm_neuron/model/nemotron_h/ssd.py` (Apache-2.0) | 512, 1024 | 60 |
| `gdn_bwd.py` (`chunk` kernel) | Gated DeltaNet chunked scan (`torch_chunk_gated_delta_rule`), used for training/prefill | [`huggingface/transformers`](https://github.com/huggingface/transformers) `@6368664`, `src/transformers/models/qwen3_next/modeling_qwen3_next.py` (Apache-2.0) | 512, 1024 | 60 |
| `gdn_bwd.py` (`recurrent` kernel) | Gated DeltaNet recurrent scan (`torch_recurrent_gated_delta_rule`), intended for single-token decode but driven over the full sequence here to check that its backward also compiles | same source | 512, 1024 | 10 |

`mamba2_ssd_bwd.py`'s two copied functions (`segmented_causal_conv1d`, `chunked_ssd_scan`) are an
unmodified, byte-for-byte copy of the source, including both functions' own docstrings and inline
comments; only the source file's other, unrelated functions and the class they are methods of are
left out, since this example only needs these two standalone functions.

Both scan functions are the "`fla` (flash-linear-attention) not installed" pure-PyTorch fallback
path their source decorates with `@use_kernel_func_from_hub_with_fallback(..., "fla")` --
einsum/matmul/cumsum/exp/masked_fill/a batched triangular solve, no NKI, no Triton. `gdn_bwd.py`
makes four deliberate changes versus the source, plus two small additions that go with the first
(an `ut_solve_mode` entry in the docstring and an `else: raise ValueError`); every other line is
unchanged -- see `gdn_bwd.py`'s own module docstring for the
full, itemized list): the source's
`if not is_torchdynamo_exporting(): solve_triangular else: <forward substitution>` branch is
replaced by an explicit `ut_solve_mode` argument (both branches are still verbatim from the source)
so the script can probe, once per run, which branch actually compiles on the target backend and use
the same one for both the device and the CPU run; the source's `ACT2FN` activation registry import
is replaced by a 1-entry local dict (`{"silu": F.silu}`, the only activation this script ever looks
up); the two scan functions' `@use_kernel_func_from_hub_with_fallback(...)` decorators are dropped
(their job -- dispatching to the optional `fla` package's fused kernel when installed -- is not
wanted here); and PEP 604 union-type hints are dropped from their signatures (no behavior change).

| File | Purpose |
| --- | --- |
| `mamba2_ssd_bwd.py` | Mamba2 SSD training/convergence check, device vs. CPU |
| `gdn_bwd.py` | Gated DeltaNet training/convergence check (chunk and recurrent kernels), device vs. CPU |
| `merge_results.py` | Combines the two scripts' result files into the one `result_line.py` reads, and computes the checks below |
| `run.sh` | Runs the Job on the current `kubectl` context and writes the result file |
| `kubernetes/recurrent-layer-backward-job.yaml` | A Job that runs both scripts, in sequence, on one Trainium chip |

## Results

Both scripts record step time and the per-step loss on device and on CPU; `first_steps_abs_diff` is
`abs(device_loss - cpu_loss)` for the first 5 steps. On the run recorded under "Verified environment"
below:

| Scan | Seq len | First step (compile included) | Steady-state step | Final device loss | Final CPU loss | Max abs diff, first 5 steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mamba2 SSD | 512 | 9.06 s | ~0.03 s | 0.00027 (step 59) | 0.00027 (step 59) | 0.00065 |
| Mamba2 SSD | 1024 | 8.68 s | ~0.03 s | 0.00027 (step 59) | 0.00027 (step 59) | 0.00156 |
| GDN chunk | 512 | 12.23 s | ~0.26 s | 0.00032 (step 59) | 0.00033 (step 59) | 0.00029 |
| GDN chunk | 1024 | 15.72 s | ~0.51 s | 0.00032 (step 59) | 0.00033 (step 59) | 0.00242 |
| GDN recurrent | 512 | 238.69 s | ~3.00 s | 0.00177 (step 9) | 0.00180 (step 9) | 0.00192 |
| GDN recurrent | 1024 | 610.56 s | ~6.71 s | 0.00259 (step 9) | 0.00183 (step 9) | 0.00467 |

The GDN recurrent kernel drives the scan with a plain Python `for` loop over every token, so it
issues one token's worth of small device ops per iteration instead of looping once per chunk. On this
backend (ops are dispatched to the device one at a time, not compiled once into a single graph the
way an XLA-style backend would), that makes its per-step cost -- and especially its first step, which
doubles as the warm-up -- scale with sequence length far more steeply than the chunk kernel's: 611 s
for one `seq_len=1024` first step, versus 16 s for the chunk kernel at the same length. That cost is
why this example limits the recurrent kernel to 10 steps (`--steps-recurrent`) while the chunk kernel
runs 60 (`--steps-chunk`); the recurrent kernel's loss trajectory above is correspondingly a shorter
sample. Its "max abs diff, first 5 steps" column is the largest of those five per-step gaps, not the
last one: for `seq_len=1024` it occurs at step 1 (device 1.87736 vs. CPU 1.88203, diff 0.00467),
where the loss itself is still 1.88 -- a roughly 0.25% relative gap, not a sign of the two runs
diverging. The per-step diffs for this config are `[0.00003, 0.00467, 0.00145, 0.00016, 0.00004,
0.00002, 0.00012, 0.00054, 0.00132, 0.00076]` for steps 0-9; every one of them, on every config this
example ran, is inside the bound `merge_results.py`'s
`device_cpu_loss_diff_below_threshold` check applies (see "Result file" below) -- this example does
not have evidence for what causes any individual step's gap, only that none of them is large enough
to call the two runs different.

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- The node group advertises the `aws.amazon.com/neuron` resource (Neuron device plugin); the Job requests one device and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint.
- The container image already ships `torch` and `torch-neuronx`; the Job installs nothing else.
- Budget real time for this Job: the GDN recurrent kernel's cost (see "Results" above) makes the whole Job take on the order of 20-25 minutes.
- With no Trainium node, the pod stays `Pending` and `run.sh` ends as not passed at its timeout; look at `kubectl describe pod -l job-name=recurrent-layer-backward`.

## Reproduce

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/use-cases/recurrent-layer-backward
./run.sh
NS_FLAG=(); [ -n "${NAMESPACE:-}" ] && NS_FLAG=(--namespace "$NAMESPACE")
[ -n "${KUBE_CONTEXT:-}" ] && NS_FLAG+=(--context "$KUBE_CONTEXT")
kubectl "${NS_FLAG[@]}" delete job recurrent-layer-backward --ignore-not-found
kubectl "${NS_FLAG[@]}" delete configmap recurrent-layer-backward-scripts --ignore-not-found
```

`run.sh` already deletes the Job and ConfigMap itself when it ends; the two `kubectl delete` lines
above are the same cleanup made explicit and idempotent, for the case where `KEEP=1 ./run.sh` was
used to leave them for inspection instead. `run.sh` writes `recurrent-layer-backward-result.json`
and the full pod log to `$RESULT_DIR`.

### Options

| Option (`mamba2_ssd_bwd.py`) | Default | Meaning |
| --- | --- | --- |
| `--seq-lens` | `512,1024` | Comma-separated sequence lengths to train at |
| `--steps` | 60 | Training steps per sequence length |
| `--hidden` / `--layers` / `--heads` / `--state` / `--chunk` | 256 / 2 / 4 / 16 / 128 | Model size, SSM state dim, chunk size |

| Option (`gdn_bwd.py`) | Default | Meaning |
| --- | --- | --- |
| `--seq-lens` | `512,1024` | Comma-separated sequence lengths to train at |
| `--kernels` | `chunk,recurrent` | Comma-separated subset to run |
| `--steps-chunk` / `--steps-recurrent` | 60 / 15 | Training steps for each kernel (`run.sh`'s Job passes `--steps-recurrent 10`) |
| `--hidden` / `--layers` / `--heads` / `--head-dim` / `--chunk` | 256 / 2 / 4 / 64 / 64 | Model size and chunk size |

## Result file

| Check | What it verifies | Expected |
| --- | --- | --- |
| `mamba2_all_configs_ran` | Every `mamba2_ssd_bwd.py` sequence length completed both the device and the CPU run without raising | `true` |
| `mamba2_no_cpu_fallback_ops` | Every device run's `torch_neuronx.get_fallback_ops()` (read around the whole training loop, cleared first) reported zero CPU-fallback ops | `true` |
| `mamba2_loss_improved_all_configs` | Both the device and the CPU final-step loss fell under 10% of that run's first-step loss, for every sequence length | `true` |
| `mamba2_device_cpu_loss_diff_below_threshold` | The device and CPU loss trajectories never differed by more than the bound below, compared at every step; NaN or inf fails | `true` |
| `gdn_all_configs_ran` | Same as `mamba2_all_configs_ran`, for every (`kernel`, `seq_len`) combination of `gdn_bwd.py` | `true` |
| `gdn_no_cpu_fallback_ops` | Same as `mamba2_no_cpu_fallback_ops`, for `gdn_bwd.py` | `true` |
| `gdn_loss_improved_all_configs` | Same as `mamba2_loss_improved_all_configs`, for `gdn_bwd.py` | `true` |
| `gdn_device_cpu_loss_diff_below_threshold` | Same as `mamba2_device_cpu_loss_diff_below_threshold`, for `gdn_bwd.py` | `true` |
| `gdn_solve_triangular_verified_on_neuron` | `probe_ut_solve_mode()` chose `triangular_solve` on the Neuron device: the batched `torch.linalg.solve_triangular` ran with zero CPU-fallback ops and its value and both gradients matched CPU | `true` |
| `scripts_match_checkout` | Added by `examples/common/run_example.py`: every script the pod ran hashes to the same SHA-256 as this checkout | `true` |

A tensor's `.device.type` is not used as evidence of "no CPU fallback": a CPU-fallback op can copy
its result back onto a device tensor without ever moving the tensor itself, so only
`torch_neuronx.get_fallback_ops()` (read via `torch_neuronx.clear_op_tracking()` before the run and
`get_fallback_ops()` after) is checked. `probe_ut_solve_mode()` in `gdn_bwd.py` applies the same
`get_fallback_ops()` check, plus a direct comparison of the solved value and both gradients against
an identical CPU computation, to the batched triangular solve specifically, before deciding whether
`torch_chunk_gated_delta_rule` can use `ut_solve_mode="triangular_solve"` at all (see `gdn_bwd.py`'s
own docstring on that function for the tolerance and its justification).

`device_cpu_loss_diff_below_threshold`'s bound (`merge_results.py`): at every step,
`|device - cpu| <= 0.05 * max(device, cpu) + 0.002`. The 5% term comes from bf16's per-op unit
roundoff of about 2^-8 (~0.39%), with more than 10x margin for that error to compound across one
training step's many ops. The 0.002 term is about 0.06% of the initial loss (~3.5); it keeps the bound
from turning into a relative test between two near-zero numbers. Its consequence: once both losses
are below about 0.002, this check no longer asserts that they agree, so the final losses near 0.0003
are compared only by eye in the table above. In the recorded run, the largest amount by which any
step exceeded the 5% term alone was 0.0012 (`chunk`, `seq_len=1024`).

`result.json`'s `mamba2_ssd_bwd` and `gated_delta_net_bwd` fields hold each script's own result
verbatim (per-config losses, step times, fallback-op lists, the `ut_solve_probe` outcome, and the
memory-snapshot best-effort fields below).

## Known limits

- This is a convergence smoke test of each scan, not a benchmark: a tiny (2-layer, 256-hidden)
  model and a fixed synthetic periodic-token task are enough to tell whether backward compiles and
  the loss moves the right way, not to measure training throughput at a useful scale.
- The recurrent kernel is only exercised as a backward-compile check (see "Results" above for why
  it is driven over the full sequence here); its real use is single-token decode, which this
  example does not exercise.
- `neuron-monitor`-based peak-memory snapshots are attempted (`try_memory_snapshot()`) but are
  best-effort: a pod's `emptyDir` disappears with the pod, so a value only written to a result file
  and never printed cannot be recovered after the Job completes if the snapshot step itself is what
  fails. Both scripts avoid depending on this for their own checks.
- Grouped-value-attention (`num_k_heads != num_v_heads`) is not exercised: `gdn_bwd.py`'s wrapper
  always uses `num_k_heads == num_v_heads`, even though the copied kernel functions do support the
  general case.
- Only one Trainium2 chip at LNC2 (4 logical NeuronCores) is tested; other LNC settings, other
  instance types, and other sequence lengths are untried.

## Verified environment

| Date | Neuron SDK | Instance | LNC | Orchestrator | Container image digest | Result | Verified in |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-24 | 2.34.0 | `trn2.48xlarge` node, 1 `aws.amazon.com/neuron` device requested (one chip) | LNC2 | Amazon EKS 1.36 | `public.ecr.aws/neuron/torch-neuronx@sha256:b348b5ff5df62eba946f671e7ffd298fd0fd5ae34862529208854aeb4b5a12a8` | Mamba2 SSD and both GDN kernels ran and converged at both sequence lengths, `ut_solve_mode=triangular_solve` (no fallback to forward substitution needed), 0 CPU fallback ops, `passed: true` | commit `adf402e` (`tree_clean: true`) |
