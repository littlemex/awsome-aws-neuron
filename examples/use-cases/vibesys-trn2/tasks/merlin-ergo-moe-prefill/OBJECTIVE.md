# Faster prefill for skewed routing: `moe_ep_prefill` (uw-syfi/merlin#151)

Make `moe_ep_prefill` (`merlin/serving/ergo/neuron/ops/moe_prefill_nki.py`) faster on one logical
NeuronCore for skewed prefill (T = 4096 and lone T = 1024 chunks), where a hot local expert gets
several consecutive 128-row work items in one call. The starting point is uw-syfi/merlin#223 (ScalarE
`square` for `relu(z)^2` on E4M1), already applied here: build on it.

## Rules

- Change only `merlin/serving/ergo/neuron/ops/moe_prefill_nki.py` and `moe_prefill_tables_nki.py`.
  Nothing else is taken from your work when it is measured.
- The function keeps its signature and keyword arguments, and its output planes stay bitwise equal to
  the pristine kernel's on every configuration the check runs (e4m1 and fp8; skewed, hot-expert,
  uniform and padded buckets).
- One-item experts, T = 1024 and uniform routing must not get slower.

## What is already known: read before planning

`merlin/serving/ergo/docs/KNOWN_DEAD_ENDS.md` and the discussion on the issue. In short:

- Multi-item weight reuse was built once (closed PR uw-syfi/merlin#92, weight-stationary G=2/4): bitwise
  equal, only 7 to 10% on BF16 at hot-skew T=4096, because the G=1 path is TensorE-bound, not weight-DMA
  bound. On the E4M1 path sequential non-interleaved reuse bounds only 0.5 to 1.3%, and the interleaved
  2-item `FP8xFP8 G=2` form hung on hardware.
- Do not use FP8 activation inputs, XPF prefetch, `block_prefill=2` or `dge_mode=none` here.
- relu^2 and several epilogue moves to GpSimd were slower.

Profile first and say where the time goes before changing anything. A measured "no gain available, and
why" is a valid outcome: record what you ruled out.

## Evaluation

The check compares output planes with the pristine kernel. The benchmark reports `time_ratio`: the
geometric mean over `e4m1` at 4096:real, 4096:hot and 1024:real of candidate time over pristine time
(wall clock of the compiled call on one core, two alternating rounds). Per-configuration numbers are in
the job's output. Test on the device with timeouts: a hang costs the whole job.
