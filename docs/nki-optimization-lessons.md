# NKI optimization lessons: pitfalls from a real-hardware Trainium2 session

This document is a catalogue of pitfalls, each with a symptom, a root cause, how to
detect it, and what to do instead. It comes from one real-hardware optimization
session on a `trn2.3xlarge` (logical-core config `NEURON_LOGICAL_NC_CONFIG=2`,
tensor-parallel degree 4), written up from the session's own logs, kernel
source, and task definitions, and checked twice by an independent reviewer
against source excerpts before publication. The goal is narrow: stop the
next person (human or agent) from re-discovering the same traps from
scratch.

This is not an introduction to NKI, to `neuron-explorer`, or to agentic NKI
development workflows in general — for that, start with the [AWS Neuron NKI
documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html),
[Neuron Explorer](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-explorer/index.html),
and the [Neuron Agentic Development](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-agentic-development/index.html)
skills/agents catalogue (`neuron-nki-writing`, `neuron-nki-debugging`,
`neuron-nki-profiling`, `neuron-nki-profile-querying`, and related agents). This
document assumes that background and only records what is specific to the traps
below — it does not restate general NKI kernel-writing or profiling guidance.

Numbers below are labelled **measured** (observed on real `trn2` hardware in this
session) or **quoted** (a vendor specification, not independently measured here).
Where a number was later retracted in the same session because the measurement
method itself was found to be invalid, that is stated explicitly — do not cite the
retracted number.

See also [`skills/neuron-nki-pitfalls/SKILL.md`](../skills/neuron-nki-pitfalls/SKILL.md)
for a short pre-flight checklist that packages this document for agent use, and
[`docs/nki-lessons/`](./nki-lessons/) for the machine-readable twin of every
lesson below — one YAML record per lesson, with the exact hardware and
software versions it was measured on, and every number's evidence in a fixed,
schema-validated shape. Every number in lessons 1–15 below has a matching
evidence entry in that directory; the appendix is the one exception — its
figures are summary/derived numbers rather than single lesson evidence
entries, and it says explicitly which parts are internal estimates rather
than independently re-derived measurements. If you add a new number to this
document, add or update its record under `docs/nki-lessons/` first (see
[`docs/nki-lessons/README.md`](./nki-lessons/README.md)).

See also [`docs/neuron-measurement-method.md`](./neuron-measurement-method.md)
for the measurement methodology this document's own numbers follow — the
rules for deciding with a full-graph A/B, reporting device time and
wall-clock separately, reconciling parts against the whole, and the other
practices that keep a number here trustworthy — with its own
machine-readable twin under `docs/neuron-measurement-method/`.

## Summary

| # | Pitfall | One-line fix |
| --- | --- | --- |
| [1](#1-a-full-readback-can-look-like-an-hbm-bandwidth-wall) | A full-buffer `.cpu()` readback used to "sync" a timing loop costs milliseconds by itself and gets mistaken for a device-side bandwidth wall | Time device work with a `[1,1]`-element readback, never a full-buffer readback |
| [2](#2-an-undeclared-in-place-write-is-invisible-to-the-caller) | Writing into a caller-owned buffer without declaring the output as an alias is invisible to the caller — any bandwidth number measured that way is unverified | Call `nki_kernel_wrapper` directly with a non-empty `operand_output_aliases`, and return the same input object by identity |
| [3](#3-nki-kernels-have-no-eager-dispatch-on-the-tested-stack) | Calling an NKI kernel without `torch.compile` fails immediately on the tested stack | NKI kernels only run through `torch.compile`; there is no eager fallback to isolate compile-graph effects |
| [4](#4-the-nc_matmul-moving-free-dimension-is-capped-at-512-on-trn2) | A matmul's moving operand free dimension is capped at 512 by an NKI assertion on trn2, and this was hit at more than one width | Keep every `nc_matmul` call's moving free dimension ≤ 512 on `nc_version.gen3` (trn2); accumulate in SBUF if you want a wider HBM write |
| [5](#5-dge_mode-can-default-to-software-dma-check-which-engine-you-actually-got) | `dge_mode` can resolve to the GPSIMD-driven software DMA path by default (observed on one kernel) | Capture a device profile and read the `hardware_dynamic_dma_*` / `software_dynamic_dma_*` fields; force `dge_mode=hwdge` if needed, but confirm the *wall-clock* floor independently (lesson 1) before crediting the engine choice |
| [6](#6-a-kernel-level-collective-can-be-much-slower-than-the-frameworks-own-collective) | `ncc.all_reduce` inside a kernel measured much slower than the framework's own `all_reduce` at this tile shape, and a single-process harness cannot even launch it | Measure a kernel-level collective's bandwidth in isolation against the framework's torch-level collective before fusing it into a critical path |
| [7](#7-isolated-micro-benchmark-wins-do-not-reliably-transfer-to-the-full-model) | A large win in an isolated micro-benchmark evaporates (or turns out to be invalid) once wired into the full model | Re-measure end-to-end after every kernel-level change; never ship on the strength of the isolated number alone |
| [8](#8-operational-pitfalls-with-a-json-driven-task-runner-over-ssm) | A generic JSON task runner's own `"env"` block looks like a default but is never read; `list-commands --instance-id` can silently drop entries | Preflight-check required variables before sending the task; use unfiltered `list-commands` or `get-command-invocation` directly |
| [9](#9-a-flat-device-exec-counthost-gap-diff-clears-the-graph-boundary-profile-opcodes-to-find-a-synchronization-heavy-kernel) | A fused kernel's production regression showed identical device-exec count and a flat host-side gap OFF vs ON — no sign of extra work at the graph boundary, but the device-total and wall-clock regression percentages did not fully reconcile | Diff device-exec count and host gap first to check the graph boundary, then profile opcodes and compare the compute-opcode share against the sync-primitive (`EVENT_SEMAPHORE`) share, reported as an inference, not a proof |
| [10](#10-isolated-single-kernel-benches-overstate-a-kernels-production-share-and-its-gains) | An isolated attention benchmark implied a 74% layer share that, on reconciliation against an independent whole-graph budget, was arithmetically impossible; a separately-fused kernel's isolated call time showed no sign of a regression that the full graph then revealed | Only a full-graph A/B against the no-custom-kernel default decides; reconcile any isolated per-kernel share against an independent whole-graph budget before reporting it |
| [11](#11-static-python-level-unrolling-instead-of-nlfori_loop-cuts-cross-engine-handoffs-for-a-large-fixed-trip-count-loop) | A kernel's dynamic (`nl.fori_loop`) inner loop paid cross-engine synchronization on every one of ~37 iterations per call, because its call site (unlike the reference it was copied from) passes a large, fixed trip count | Replace the dynamic loop with a trace-time Python `for` loop (full unrolling) when the trip count is fixed, known at trace time, and large — re-verify correctness on a small shape first, and re-measure end to end |
| [12](#12-a-correct-fully-fused-nki-kernel-can-still-be-slower-than-the-compilers-own-default-lowering) | A hand-fused attention+MLP+collectives kernel was numerically correct and its isolated call time showed no problem, but it measured clearly slower than the default (no-custom-kernel) path on the full production graph | Correctness and a clean isolated call time are not evidence of a production win; decide with a full-graph A/B against the no-custom-kernel default |
| [13](#13-stale-device-holding-processes-make-the-next-device-touching-task-fail-at-init-preflight-and-process-group-cleanup-fix-it) | A device-touching task failed on a port collision caused by another job still holding resources from an earlier, unrelated run | Preflight the device/ports for holding PIDs before starting a device-touching step, and isolate each step into its own process group so a cancelled run only cleans up after itself |
| [14](#14-a-square-test-shape-can-hide-a-weight-layout-transpose-orientation-bug-that-shape-checking-alone-would-not-catch) | A kernel compiled and ran cleanly but produced near-zero-correlation output, because a weight tensor's [in,out] vs. [out,in] layout was swapped and the square verification shape (1024×1024) could not surface this via a shape error | Assert the expected weight layout explicitly, prefer a non-square verification shape for layout-sensitive kernels, and always check numerical correctness before trusting a performance number |
| [15](#15-the-nki-compile-cache-keys-a-kernel-on-its-entry-functions-source-only) | An edit in a helper function of a kernel changed neither its time nor its output, because the compile cache returned the kernel compiled before the edit | Give every version of the kernel sources its own `NEURON_LIBTORCH_CACHE_ROOT` |
| [16](#16-the-neff-compile-cache-key-hashes-a-modules-source-locations) | The same kernel code, checked out to a different path (or with one unrelated comment line added), got a different compile-cache key and recompiled from scratch | Compile from one fixed, shared path, or strip source locations from the module before it is hashed into the key |
| [17](#17-a-busy-trn2-chip-throttles-in-two-stages) | A busy chip throttles in two independent stages — a fast one that settles in under a minute, and a slower averaged power budget that only shows up after several minutes — and a 20-second warm-up clears only the first | Measure a busy chip's cost over at least 5–10 minutes of continuous load, drop the settling window, and report mean power alongside the time |
| [18](#18-the-neuron-driver-has-undocumented-settable-performance-profiles) | An undocumented, ioctl-settable driver performance profile measurably changes a power-limited workload's throughput, is not reset between jobs, and nothing in the stack reports it | Record `current_perf_profile` with every benchmark result, and check or force it to 0 at the start of a job |
| [19](#19-a-matmuls-energy-depends-on-the-values-of-its-operands) | A kernel-level byte-count reduction did not cut a busy chip's energy as much as expected | Get a component-level energy breakdown before assuming HBM bytes moved is the dominant lever; on this chip, operand values and matmul count dominated instead |

## 1. A full readback can look like an HBM bandwidth wall

*Structured record: [`docs/nki-lessons/01-readback-sync-bandwidth-illusion.yaml`](./nki-lessons/01-readback-sync-bandwidth-illusion.yaml)*

**Symptom.** A family of NKI write-only kernels, built to isolate HBM write
bandwidth from everything else, kept landing at roughly the same bandwidth
across chunk size, static vs. dynamic indexing, or DMA engine choice: mostly
3.6–4 GB/s, with one outlier of ~3.0 GB/s at chunk width 512 — against a
quoted Trainium2 HBM bandwidth of about 2.9 TB/s/chip (quoted, not measured in
this session — see [Trainium2 architecture
docs](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)).
A gap of that size (roughly three orders of magnitude) was wrongly treated for
most of a session as a real, if extreme, DMA access-pattern problem.

**Root cause.** The benchmark harness synchronized every warm repetition with
`result.cpu()` over the *entire* output buffer — a `[9472, 4096]` bf16 tensor,
about 77 MB — to force the device to finish before stopping the clock. That full
readback alone costs roughly 18 ms, independent of what the kernel did. Splitting
one warm call's wall time into three windows settled it (measured): the compiled
call itself, ~0.2–0.4 ms; a *tiny* `[1,1]`-element readback that forces device
completion with a negligible host transfer, ~0.25–5 ms depending on how much
device work precedes it; and the *full*-buffer readback, ~17.7–18.4 ms. That
~18 ms full-readback cost showed up in the same range on a plain XLA matmul
path that used no NKI kernel at all — proving the "~3.6 GB/s wall" was never a
device-side write bandwidth at all. A device-level profile capture of the same
NEFF (`neuron-explorer`, device time, not wall-clock) showed `total_exec_time` /
`dma_active_time` around 230 microseconds for the write across both LNC
programs (~155 MB combined) — about 674 GB/s over those bytes (measured;
derived as bytes / device time), roughly a quarter of the quoted per-chip peak
and still over 100x higher than the ~3.6–4 GB/s full-readback-derived
figures for this same write.

**How to detect it.** Any time a wall-clock number derived from a Python-side
timing loop looks suspiciously stable across changes that should matter (chunk
size, indexing, DMA engine), split that loop into the three windows above:
compiled call, tiny `[1,1]` readback, full readback. If window 2 is small and
window 3 matches the number you were chasing, you were measuring the readback
cost of your own harness, not the kernel.

**What to do.**

- Never synchronize a per-rep timing loop with a full-buffer `.cpu()`. Use
  `out[0:1, 0:1].cpu()` (or the smallest slice that forces device completion)
  instead.
- A production inference loop that keeps tensors on-device across layers does
  not pay this cost at all — it only shows up in a microbenchmark harness that
  reads results back every rep. Treat a "bandwidth" number derived from such a
  harness as a harness artifact until proven otherwise with a device-level
  profile.
- When in doubt, cross-check the wall-clock number against a device profile's
  own `dma_active_time` / `total_exec_time`, not just against another
  wall-clock number.

## 2. An undeclared in-place write is invisible to the caller

*Structured record: [`docs/nki-lessons/02-undeclared-alias-invisible-write.yaml`](./nki-lessons/02-undeclared-alias-invisible-write.yaml)*

**Symptom.** A family of kernels wrote into a caller-passed buffer without
declaring the output as an alias of that input, relying on the write being a
visible side effect anyway. Measured bandwidths for this pattern looked much
higher than the readback-tax floor from lesson 1 (up to roughly 97 GB/s in
the best case seen) — figures that are retracted below. When the same pattern
was wired into a real production kernel and probed from the outside, the
destination buffer — pre-poisoned with `NaN` — stayed `NaN` on both read paths
that actually executed: the call's own return value, and a separate, later
eager `.cpu()` read. A third attempt, a fully eager (non-compiled) call, did
not execute at all — it raised the `NotImplementedError` from lesson 3 before
it could read anything, so it contributes no evidence either way. The write
was never shown to be visible to the caller through any read path that
actually ran.

**Root cause.** The normal calling convention for an NKI kernel (`wrap_nki` /
`NKIHOPCaller.__call__`) hardcodes `operand_output_aliases={}` — it has no
parameter for declaring that an output aliases an input. Passing a buffer
argument and mutating it without returning it is an *undeclared* mutation, and
this backend's own compile-time analysis records it as `Mutated inputs: []`:
there is no contract for the caller to observe that write at all. The only
verified-working convention for a real in-place write is the one used by
`vllm_neuron/functional/recurrent_state.py`'s `write_rows_inplace`: call
`nki_kernel_wrapper` *directly*, bypassing `wrap_nki`, and pass
`operand_output_aliases={<argument index>: <output index>}` explicitly — and the
kernel itself must `return` the *same* input object, by identity, with no
reshape or re-allocation applied to the returned handle. The NKI compiler's own
tracer (`compile_nki` → `NirResult.build_config().operand_output_aliases`) only
records the alias when both of these are true.

**How to detect it.** Pre-poison the destination buffer with `NaN` before the
call. Read it back two ways: through the call's own return value, and through
a separate later eager read. If neither clears the poison, the mutation is
undeclared and invisible — any bandwidth number derived from "it must have
written, because the total got faster" is unverified. (A fully eager,
non-compiled call is not a usable third check here — it fails outright before
reading anything; see lesson 3.)

**What to do.**

- For any kernel meant to write in place into a caller-owned buffer, call
  `nki_kernel_wrapper` directly with an explicit, non-empty
  `operand_output_aliases`, and have the kernel return the identical input
  tensor object by identity.
- Once measured with declared aliasing, the write was visible, and the
  full-readback wall-clock figure for this session's write pattern was
  ~3.67 GB/s (21.4 ms) (**measured**) — a number dominated by the readback
  cost from lesson 1, and **not** the device write bandwidth. The earlier,
  much larger undeclared-mutation figures for this same write pattern
  (up to ~97 GB/s) are retracted — they never actually observed the write,
  and are partly attributable to dead-code elimination rather than a real
  effect (see lesson 7). Do not reuse them.

## 3. NKI kernels have no eager dispatch on the tested stack

*Structured record: [`docs/nki-lessons/03-no-eager-dispatch-for-nki-kernels.yaml`](./nki-lessons/03-no-eager-dispatch-for-nki-kernels.yaml)*

**Symptom.** An attempt to call an NKI kernel directly, without
`torch.compile`, to test whether the compiled graph itself was inserting extra
copies or syncs around a write.

**Root cause.** On the tested stack (`nki` 0.8.1, dispatch key `PrivateUse1`),
`nki_kernel_wrapper` is a `HigherOrderOperator` with a dispatch kernel only
for the compiled path; there is no eager-mode dispatch kernel registered.
This was only verified on that stack — it is not a claim about every NKI
version or backend. The call fails immediately with:

```text
NotImplementedError: could not find kernel for HigherOrderOperator nki_kernel_wrapper at dispatch key DispatchKey.PrivateUse1
```

**How to detect it.** This exact error, raised the moment an NKI kernel is
invoked outside `torch.compile`.

**What to do.** Any NKI kernel can only be exercised through
`torch.compile(backend=register(), fullgraph=True, dynamic=False)` (or the
equivalent compiled entry point your stack uses). A question like "is the
compiled graph adding overhead around this kernel" cannot be answered by
dropping `torch.compile` — it has to be answered by comparing the compiled
graph's own trace or profile, not by trying an eager fallback that does not
exist.

## 4. The `nc_matmul` moving free dimension is capped at 512 on trn2

*Structured record: [`docs/nki-lessons/04-matmul-free-dim-512.yaml`](./nki-lessons/04-matmul-free-dim-512.yaml)*

**Symptom.** An attempt to widen a tiled linear layer's output-block width
(the chunk size used for both the matmul and the following HBM write) above
512 — to 1024, then to 4096 — to reduce the number of small HBM writes.

**Root cause.** `torch.compile`/dynamo tracing fails with:

```text
AssertionError: Matmul moving free dimension 4096 exceeds max 512 for nc_version=nc_version.gen3
```

(verbatim, **measured** on real hardware; reproduced again at 1024). NKI
enforces this limit for `nc_version=nc_version.gen3` at the toolchain level
(a `torch.compile`/dynamo-time assertion); we infer that it reflects an
underlying hardware constraint on the `nc_matmul` moving operand's free
dimension, but this session only observed the toolchain's own assertion, not
a lower-level hardware trace. Either way, 512 is not a kernel-side tile-size
parameter you can tune past.

**Open.** An earlier production-kernel run at a block width of 1024
completed and produced full-model A/B numbers, yet a later probe at the same
width of 1024 hit the assertion above. This was not resolved in this
session — whether the two runs differed in operand role, code path, or some
other factor has not been established. Treat 1024 as unverified until this
is resolved; do not assume it is safe just because one earlier run appeared
to pass.

**How to detect it.** This `AssertionError`, verbatim, during
`torch.compile`/dynamo tracing of any kernel that calls `linear()`/`nc_matmul`
with a wider moving operand.

**What to do.**

- Keep every individual `nc_matmul` call's moving free dimension ≤ 512 on trn2.
  Treat 512 as the ceiling to design around, not a tuning target.
- If the goal is a wider, less frequent HBM write, accumulating several
  ≤512-wide matmul results into one SBUF tile before issuing a single wider
  DMA write is one way to work around the *write* chunk-size limit without
  violating the matmul instruction's own constraint. This exact accumulation
  approach was not itself tested end to end in this session, so it is not
  shown to help — treat it as an untested idea, not a verified fix.
- A related, and actually tested, change in this session was widening the
  *write* from 512 to 1024 (an isolated full-readback-timed benchmark showed
  an improvement; see lesson 7 for the full-readback caveat and the gap
  between that isolated number and what moved end to end). The real kernel's
  full-model A/B moved by only about 0.27–1.02 percentage points for that
  change — re-measure end to end before trusting any isolated number here,
  and see the open item above about 1024 also hitting the matmul assertion
  on a different code path.

## 5. `dge_mode` can default to software DMA: check which engine you actually got

*Structured record: [`docs/nki-lessons/05-dge-mode-software-dma-default.yaml`](./nki-lessons/05-dge-mode-software-dma-default.yaml)*

**Symptom.** Wanting to know whether a slow-looking DMA write was actually
routed through the hardware DMA engine or a software-driven path.

**Root cause / detail.** `nisa.dma_copy`'s `dge_mode` parameter defaults to
`unknown` (the compiler's choice). A real device profile capture
(`neuron-explorer`, `capture -t profile`, of the kernel's own NEFF) of one such
write found it going through the GPSIMD-driven *software* dynamic-DMA path
(**measured**: `software_dynamic_dma_size_percent≈0.9995`,
`gpsimd_engine_active_time_percent≈39%`, `hardware_dynamic_dma_active_time=0`).
Passing `dge_mode=nisa.isa.dge_mode.hwdge, engine=nisa.isa.engine.sync` explicitly
moved the same write to the hardware DMA path (**measured**:
`hardware_dynamic_dma_size_percent≈0.9996`, GPSIMD unused). This is one
observed instance, not a claim that the default always resolves to software
DMA, and whether `hwdge` is actually faster at the device level than the
software path was not established in this session — see the wall-clock
caveat below.

**How to detect it.** Capture a device profile of the kernel's NEFF and read the
`hardware_dynamic_dma_*` / `software_dynamic_dma_*` / `gpsimd_engine_active_time_percent`
fields — see the Neuron Explorer / NKI profiling skills linked at the top of
this document for how to capture and query a profile in general. Do not infer
the engine choice from wall-clock time alone.

**What to do.**

- Do not assume the compiler picked the hardware DMA path for a
  latency-sensitive write. If it matters, pass `dge_mode=hwdge, engine=sync`
  explicitly and confirm the switch with a profile capture.
- Important caveat found in the same session: switching to `hwdge` changed the
  device-level engine classification but did **not** change the measured
  Python-side wall-clock bandwidth for the kernel in question — that wall-clock
  number was dominated by the readback tax from lesson 1, not by which DMA
  engine did the write. Confirm which floor you are actually looking at (a
  device-level profile number, or a wall-clock number) before crediting an
  engine-selection change with a win.

## 6. A kernel-level collective can be much slower than the framework's own collective

*Structured record: [`docs/nki-lessons/06-collective-bandwidth-gap.yaml`](./nki-lessons/06-collective-bandwidth-gap.yaml)*

**Symptom (launch).** An attempt to call `ncc.all_reduce` from inside the
single-process verification harness used for this file's other kernels, with a
degenerate tensor-parallel size of 1.

**Root cause (launch).** `ncc.all_reduce` requires a real multi-rank launch
context (a root communication ID plus a registered device mesh) even for a
degenerate single-rank call. In the single-process harness, NKI's fake-tensor
shape inference fails with `AttributeError("'NoneType' object has no attribute
'_value'")`. Any kernel that calls this collective needs a real multi-rank spawn
harness to be exercised at all — a single-process smoke test is not sufficient
even to compile-check it.

**Symptom (bandwidth).** Once correctly launched at a real tensor-parallel
degree of 4, the collective was numerically correct (**measured**, cosine
similarity against a CPU reference ≈0.999975) but fusing it into the kernel's
critical path made the full kernel roughly 2.1x *slower* than the same kernel
without that fusion (**measured**, full-readback-timed standalone comparison
— see lesson 1 for why a full-readback wall-clock number is not, by itself,
a device-side bandwidth measurement).

**Root cause (bandwidth).** Measured in isolation (matmul-free, pure collective
over the full per-layer tensor), the kernel-level `ncc.all_reduce`'s effective
bandwidth was **measured** at ~0.84 GB/s, against ~86 GB/s for the framework's
own torch-level all-reduce collective on the identical tensor size. The byte
accounting behind these two numbers was not fully reconciled before the
session ended: the ~0.84 GB/s figure uses the per-LNC-program transfer size
(~38.8 MB), while the ~86 GB/s figure uses the full tensor (~77.6 MB). A
like-for-like comparison would put the kernel-level collective closer to
~1.7 GB/s and the gap closer to ~50x, not the ~100x a naive division of the
two numbers as reported suggests. Neither number's timing states a sync
method (lesson 1) either, so if the slower path's number includes any
full-buffer-readback cost, the real gap could be smaller still. Until this is
reconciled, treat the gap as "much slower, on the order of tens of times to
roughly 100x as originally computed" rather than a single precise multiplier.
The compile log for the slow path carried a "Falling back to intermediate
buffer in HBM" warning. Reducing the call count (37→10 across tasks) and
switching the loop between a statically unrolled Python loop and a dynamic
(`nl.fori_loop`) loop did not move this number in the follow-up experiments
tried; the underlying cause was not identified.

**How to detect it.** Measure a kernel-level collective's isolated bandwidth
against the framework's own torch-level collective at the identical total
transfer size before fusing it into anything, and state the byte count and
sync method for both sides of the comparison. Watch the compile log for
"Falling back to intermediate buffer in HBM".

**What to do.** Do not assume a kernel-level collective primitive is a drop-in,
free replacement for the framework's torch-level collective. Measure it in
isolation first, with matching byte counts and a stated sync method on both
sides, and treat a gap of an order of magnitude or more against the
torch-level collective as a stop sign for that fusion, not as something to
tune away with loop-structure changes.

## 7. Isolated micro-benchmark wins do not reliably transfer to the full model

*Structured record: [`docs/nki-lessons/07-isolated-bench-not-transferable.yaml`](./nki-lessons/07-isolated-bench-not-transferable.yaml)*

**Symptom.** A recurring pattern across this session: a change measured a large
win in an isolated kernel micro-benchmark, but delivered little or no
improvement — or turned out to be an invalid measurement — once wired into the
full model and re-measured end to end. Three separate instances of this in one
session:

- Moving two intermediate buffers from a shared, cross-program HBM allocation
  to a private, per-program one appeared to give a very large (~77x) isolated
  write-bandwidth speedup. That figure was itself partly inflated by dead-code
  elimination in the isolated benchmark and is not a valid speedup. The same
  change produced **no measurable improvement** (within noise) in either the
  kernel's own standalone time or the full 36-layer model's end-to-end A/B
  once applied to the real kernel.
- Widening an isolated write-only benchmark's chunk size from 512 to 4096
  improved its full-readback-timed bandwidth from ~3.0 to ~3.69–3.71 GB/s
  (roughly 19% less time for the readback-dominated window). The real kernel
  could only be widened to 1024, not 4096 — 4096 hits the 512-wide
  `nc_matmul` ceiling from lesson 4 directly — and that smaller,
  non-equivalent change moved the full 36-layer model's A/B by 0.27–1.02
  percentage points (lesson 4 separately flags that even 1024 itself hit
  that same assertion on a different code path, unresolved). The isolated
  and production changes are different widths, so this is not a clean
  transfer test.
- An attempted-aliasing kernel (mutating a buffer *without* declaring
  `operand_output_aliases` — see lesson 2) combined with static, rather than
  dynamic-loop, indexing measured bandwidths up to roughly 80 GB/s in an
  isolated benchmark. That figure is retracted: write visibility was never
  proven for this pattern. Once the same combination was wired into the real
  production kernel, the write was not visible to the caller at all under any
  read path that actually ran (see lesson 2) — the entire isolated result had
  to be retracted as unverified, not merely discounted.

**Root cause.** An isolated micro-benchmark necessarily removes context that the
full kernel still has: other memory traffic competing for the same engines,
scheduling and overlap decisions the compiler makes differently when more work
surrounds a given operation, and — as lessons 1 and 2 show — sometimes the
isolated benchmark's own measurement method is the thing that was wrong, not
just unrepresentative.

**What to do.**

- Treat an isolated kernel micro-benchmark number as a hypothesis, not a
  result. Re-measure the full model end to end (the same A/B comparison you
  will ultimately report) after every kernel-level change before claiming
  credit for it.
- When an isolated win does not transfer, do not assume the isolated number was
  simply "diluted" by other costs — check lessons 1 and 2 first: the isolated
  number itself may not have been measuring what it claimed to measure.
- Set a numeric bar (for example, "this kernel fusion is only worth continuing
  if it halves the targeted sub-operation's measured end-to-end cost") before
  starting the work, and actually stop when the end-to-end measurement misses
  it — several optimization directions in this session (matmul-free-dimension
  tuning, intermediate-buffer placement, write-chunk-width tuning, a
  kernel-level all-reduce fusion) were each abandoned after failing to trace,
  regressing in standalone timing, or showing little end-to-end benefit,
  rather than tuned further in isolation.

## 8. Operational pitfalls with a JSON-driven task runner over SSM

*Structured record: [`docs/nki-lessons/08-task-runner-env-and-ssm-ops.yaml`](./nki-lessons/08-task-runner-env-and-ssm-ops.yaml)*

These are not NKI-specific, but they cost real device idle time in this session
and apply to any generic JSON-driven remote task runner invoked over AWS Systems
Manager (SSM) Run Command.

**A task JSON's own `"env"` block can be documentation only.** A task failed
about 84 minutes into an otherwise-idle capacity window (elapsed idle-window
time when the task failed) with a missing
required-variable error (the `${VAR:?set VAR}` shell idiom), because the
runner's launcher script never passed `--env` for that variable. The task
JSON's `"env"` object existed and looked like a set of defaults, but the task
runner never read it — only `--env` flags passed on the runner's own command
line were exported into the remote shell. This happened twice in the same
project before it was fixed. The fix that stuck: add a preflight check to the
orchestrating script (on the machine that invokes SSM, before the command is
even sent) that scans the task's rendered commands for every
`${VAR:?...}`-style required variable and refuses to send the task unless every
one of those names was supplied via `--env` on this invocation. This turns a
failure that previously surfaced only after a full SSM round trip (and
sometimes a long one) into an immediate, local error.

The general lesson: when a generic task-definition schema has a field that
looks like it configures the runner (an `"env"` block, a `"timeout"`, whatever
your schema calls it), verify by reading the runner's source that the field is
actually consumed — do not assume a schema implies behavior.

**`aws ssm list-commands --instance-id <id>` can silently drop entries.** A
known command ID was missing from that filtered listing. The unfiltered
`list-commands` (no `--instance-id` filter) and `get-command-invocation
--command-id <id>` directly were both consistent and correct every time this
was cross-checked. The root cause of the drop (a service-side consistency
window, a pagination issue, or something else) was not identified in this
session. Treat the instance-filtered listing as unreliable for auditing what
ran; use the unfiltered listing or a direct invocation lookup instead.

**Do not leave a reserved accelerator idle while writing up a finding.** Queue
the next measurement or rerun as a background command before spending time on
analysis or write-up, rather than leaving the device idle until the next step
is fully decided.

**An "it ran" claim needs independent evidence.** A command ID, a result-file
hash, or an equivalent reference that lets someone else confirm the run
actually happened (and what exactly ran) should travel with any claim that a
measurement was taken on real hardware.

## 9. A flat device-exec-count/host-gap diff clears the graph boundary; profile opcodes to find a synchronization-heavy kernel

*Structured record: [`docs/nki-lessons/09-profile-opcodes-semaphore-share.yaml`](./nki-lessons/09-profile-opcodes-semaphore-share.yaml)*

**Symptom.** A fused alternative MLP kernel measured a reproducible
production-level regression against the unfused default path (token-split
variant: +30.8% to +31.7% wall-clock across repeated full 36-layer A/B runs;
norm-fused variant: +25.06% wall-clock), after two already-tried levers — DMA
engine selection (lesson 5) and write chunk size (lessons 4 and 7) — had each
been shown not to move the number. The open question was whether the
regression's cause sat at the compiled-graph/kernel boundary (extra copies,
layout conversions, lost operator fusion, broken overlap with the collective)
or inside the kernel's own device execution.

**Root cause.** A device-execution-trace diff of the actual production serving
path, OFF vs ON (first at 5 profiled generator iterations, then again at 10 to
check it held), showed (**measured**): an identical device-execution-instruction
count in both variants (180=180, then 360=360); a host-side gap increment of
only +3.3% at 5 iterations (and a sign-flipped, noise-level difference at 10);
and zero instances of the all-reduce collective ever overlapping with another
device execution in either variant. That finds no sign of extra executions or
host-side overhead being inserted at the compiled-graph/kernel boundary — it
does not, by itself, rule out something subtler inside an existing execution
(lost operator fusion that still executes, added layout work folded into an
existing op). Device time alone rose +32.06% (5 iterations) / +31.95% (10
iterations), accounting for most of the *traced* increase in absolute terms
(~96%, i.e. 2587 of the 2695 ms increase at 5 iterations). But device time
plus host-side gap *together* rose only ~23.8% at 5 iterations (11,301.05 ms
→ 13,996.05 ms) — this does not match the separately-measured production
wall-clock regression of +30.8% to +31.7%. That mismatch between the
device-profile's own total-increase percentage and the wall-clock A/B
percentage was not reconciled in this session; the two should not be read as
directly corroborating each other just because they are numerically close.

A follow-up opcode-level profile of standalone NEFFs of the same two kernels
at production shapes (compiled separately for this profiling pass, not
confirmed to be the literal NEFF objects executed inside the production
serving trace above; cross-checked instead against a separate tiny-readback
wall-clock measurement of the same standalone kernels — close agreement
there is evidence the right standalone NEFF was captured, not evidence it
matches the production trace exactly) found: the tool's own per-opcode
`active_time_percent` field is relative to `total_exec_time` (the
`EVENT_SEMAPHORE` sync-engine opcode alone showed 96.7% of `total_exec_time`
for the token-split variant). Because several engines execute in parallel,
summing every engine's own percentage of `total_exec_time` this way does not
partition anything meaningful (not a true 100%), and this per-opcode number
disagreed with the profile's own top-level `sync_engine_active_time_percent`
field (2.8%) for a reason not confirmed in this session (the two fields
likely use different aggregation methods). To compare the two kernels'
*shape* instead of trusting either of those fields directly, each opcode's
active time was re-normalized against the sum of every opcode's own active
time across all 5 engines instead — a "share of summed instruction-time
budget" view, not a wall-clock-time view. Under that re-normalization: the
default MLP spent ~61.7% of that budget on `tensor/MATMUL` + `tensor/LDWEIGHTS`
(real matrix-multiply work), with `EVENT_SEMAPHORE` at only ~8.6% summed
across engines. The fused kernel's token-split and norm-fused variants (one
set of per-engine values, approximately representative of both) spent only
~24% on the same two matmul-related opcodes, with `EVENT_SEMAPHORE` (summed
across sync, vector, tensor, scalar, and gpsimd) at ~58% — more than the
matmul work itself. The same profile also showed `hardware_dynamic_dma_size_percent=0%`
for both fused variants (all DMA bytes software/GPSIMD-driven — the same
symptom lesson 5 found on an isolated write-only kernel, now confirmed
directly on a production-shape kernel).

Taken together, this profile is **consistent with** a synchronization-heavy
kernel, and we **infer** that the fused kernel's hand-written, tile-by-tile
DMA orchestration (the `to_bt_range` conversion) is the likely driver — but
this is an inference, not a direct measurement of the critical path: summed
`EVENT_SEMAPHORE` active time across parallel engines can include time spent
waiting on a slow DMA engine or another engine, not only "pure" inter-engine
coordination overhead, and the simultaneous `hardware_dynamic_dma_size_percent=0%`
finding means the software-DMA-path symptom from lesson 5 has not actually
been separated out from the synchronization-share finding here. Neither the
default `dge_mode` nor the one chunk width tried (512→1024, which moved the
A/B by only 0.27–1.02 points) removed the regression, but this does not
positively rule either one out as a contributor — lesson 5 separately found
that `hwdge`'s device-level speed was never established, and no chunk width
beyond 1024 was tried in the real kernel (lesson 4). No experiment that
directly reduced the *number* of synchronization points was run in this
session to confirm the inference.

**How to detect it.** When a kernel-level regression is confirmed end to end,
first check the graph boundary: diff a production device-execution trace OFF
vs ON. An identical device-execution-instruction count and an essentially
flat host-side gap find no sign of extra executions or host-side overhead
being inserted at the boundary — but compare total time (device + host gap)
against the independently-measured wall-clock regression in absolute terms,
not just by eyeballing whether two percentages look similar; a mismatch
between them is itself worth recording, not explaining away. Then capture an
opcode-level profile of the kernel's own NEFF and compare the share of real
compute opcodes (matmul/load-weights) against the sync-primitive opcode(s) —
`EVENT_SEMAPHORE` on this stack — normalized against the sum of every
opcode's own active time, stating explicitly that this is a share of summed
instruction-time budget, not a share of wall-clock time. A kernel whose
sync-primitive opcode share approaches or exceeds its own compute-opcode
share is a candidate for being synchronization-heavy, but confirm this is not
simply reflecting time spent waiting on a slow DMA engine (check
`hardware_dynamic_dma_size_percent` alongside it) before treating
synchronization overhead and DMA-engine choice as cleanly separate causes.

**What to do.**

- Do not keep re-tuning a lever already shown not to move the isolated or
  production number (here: default `dge_mode`, and the one chunk width
  tried) without a reason to expect a different result — but do not treat
  "not shown to help at the settings tried" as "ruled out everywhere";
  `hwdge`'s own device-level speed and other chunk widths remain untested.
- A kernel with a high synchronization-primitive opcode share is a candidate
  for reducing the *number* of synchronization points its own DMA
  orchestration issues (coarser tiles, fewer per-layer DMA/orchestration
  calls) — a different lever from widening how much each individual write
  transfers (the chunk-width lever already tried in lessons 4 and 7). This
  lever was identified but not attempted in this session, so it remains a
  hypothesis, not a verified fix.
- Cross-check an opcode-level profile's standalone NEFF against a
  tiny-readback wall-clock measurement of the same standalone kernel before
  trusting any opcode-level number from it — this confirms the standalone
  capture matches the kernel you think it does, not that it matches a
  production serving trace exactly.
- If a profile's per-opcode percentages do not add up against its own
  top-level summary fields, check which total each side normalizes against
  before concluding either number is wrong (see the `EVENT_SEMAPHORE`
  denominator mismatch above) — and report both the raw tool output and any
  re-normalization you apply, rather than only the re-normalized number.

## 10. Isolated single-kernel benches overstate a kernel's production share and its gains

*Structured record: [`docs/nki-lessons/10-isolated-bench-overstates-kernel-share.yaml`](./nki-lessons/10-isolated-bench-overstates-kernel-share.yaml)*

**Symptom.** Two unrelated attempts in the same session to use an isolated
single-kernel (or single-call) benchmark to make a production decision both
turned out to be misleading, in opposite directions. (1) A standalone,
tiny-sync-timed measurement of just the flash-attention kernel at production
per-layer shape read ~32.7ms per layer, and combined with the already-known
default MLP kernel time (~5.36ms) to imply attention was ~74.0% of the known
44.2ms/layer device budget. (2) A fully correct, hand-fused
attention+MLP+collectives kernel measured only 8.34–8.46ms per isolated,
warm, post-compile call — with no sign of any problem — before it was wired
into the real serving path.

**Root cause.** An isolated kernel (or single-call) benchmark necessarily
removes context that the real 36-layer production graph still has: other
layers' weight-DMA prefetch and independent computation overlapping with
this call's own synchronization waits, and scheduling/overlap decisions the
compiler makes differently when more surrounding work is present. This
caused the isolated number to misrepresent the kernel's real production
contribution in both directions observed in this session.

*Case 1 (overestimate, attention share).* The ~32.7ms isolated attention
figure (and the derived ~74.0% share) was retracted after a
parts-vs-whole consistency check: the production default (non-NKI)
attention path (`model.core.attend`), measured standalone at the identical
shape with the identical tiny-sync method, came out to ~82.9ms warm —
which, on its own, already exceeds the independently-measured,
full-36-layer-graph-derived budget of 44.2ms/layer (a measurement that
sliced the real graph at layer boundaries, not an isolated call). An
82.9ms single-stage isolated number cannot fit inside a 44.2ms/layer total
budget; the isolated number is the one that is wrong. The same overestimate
logic almost certainly also applies to the ~32.7ms NKI-attention figure,
for the same reason, though this was not separately re-measured.

*Case 2 (silent miss, kernel fusion).* The hand-fused attention+MLP
kernel's isolated post-compile call time (8.34–8.46ms/call) showed no sign
of any regression. Only the full production 36-layer A/B (iters=10,
correctness gated first against a CPU reference, otherwise-identical
configuration, compared against the day's default path with no custom
attention or MLP kernel at all — not against a previous, separately-fused
kernel) revealed a real regression (see lesson 12): wall-clock median
2428.037ms → 2747.047ms (+13.14% worse), device_ms_sum 16141.381ms →
19317.813ms (+19.68% worse). Correctness was never in question
(cos=1.000040, rel_l2=0.006781 against a real 4-rank CPU-reference check) —
only the isolated performance number was misleading.

Two further levers tried earlier in the same session — tile width, and
explicit double buffering of DMA against matmul — showed zero effect
already in their own isolated benchmarks, and were therefore not promoted
to a full-graph A/B on that basis alone, except for double buffering,
which was still cross-checked against the full 36-layer graph anyway (per
an explicit instruction to do so) and confirmed null there too
(device_ms_sum −0.16%, wall-clock +0.82%, both noise-level). That is the
one case in this session where the isolated bench's prediction and the
full-graph result agreed; the two cases above are the ones where they did
not.

**How to detect it.** Before trusting an isolated kernel-level number for
either a "what is using the time" question or a "does this change help"
question, run two checks. First, reconcile the isolated number against an
independently measured whole-graph budget for the same scope wherever one
exists: if an isolated single-call number, taken at face value, already
exceeds (or, by simple multiplication by its call count, would exceed) the
known total budget for that scope, the isolated number is the one that is
wrong, not the total. Second, for any decision about whether to ship or
abandon an optimization, always run the full production A/B (iters≥10,
correctness gated first, otherwise-identical configuration except the one
flag under test, compared against the default path with no custom kernel
at all, not against your own previous kernel version) before deciding — an
isolated micro-benchmark number, however clean it looks, is a hypothesis
about direction only, not a result.

**What to do.**

- Never report a layer/kernel share derived purely from an isolated number
  (even a simple per-call-time times call-count multiplication) without
  first checking it against an independent whole-graph measurement of the
  same budget.
- Never ship (or abandon) an optimization on the strength of an isolated
  benchmark alone — decide only with a full 36-layer A/B against the
  no-custom-kernel default, run at iters≥10 with correctness gated first.
- When an isolated bench's result disagrees with the full graph, treat the
  full graph as correct and retract the isolated-derived claim explicitly
  (do not quietly stop citing it) — see the retraction in this lesson's own
  evidence.

## 11. Static Python-level unrolling, instead of `nl.fori_loop`, cuts cross-engine handoffs for a large, fixed-trip-count loop

*Structured record: [`docs/nki-lessons/11-static-unroll-cuts-cross-engine-handoffs.yaml`](./nki-lessons/11-static-unroll-cuts-cross-engine-handoffs.yaml)*

**Symptom.** The fused MLP kernel (lesson 9) was confirmed to spend a large
share of its instruction-time budget on cross-engine `EVENT_SEMAPHORE`
synchronization rather than on matmul/load-weights work, with no lever yet
found that reduced it. The kernel's own `linear()` helper (copied from an
already-tuned reference implementation) takes a `static` argument, always
left at its default `False`, that had never been benchmarked.

**Root cause.** `linear()`'s own token-tile and output-block loops go
through a shared helper, `tloop(n, body)`: if `n==1` it calls `body(0)`
directly; if `n>1` it uses `nl.fori_loop` (a dynamic loop), paying one
round of cross-engine synchronization per iteration. The reference
implementation this was copied from almost never pays this cost, because
its own call sites happen to pass a small `n` (it processes one small
per-call token range at a time, interleaved with attention in the same
trace). This kernel's own call site is different: it processes all ~37
token tiles in one call, so `static=False` means ~37 dynamic-loop
iterations per `linear()` call, each paying its own synchronization
overhead. Setting `static=True` replaces the `nl.fori_loop` with a
trace-time Python `for` loop — full unrolling — removing that
per-iteration synchronization entirely in exchange for a larger compiled
trace.

This only pays off when the loop's trip count is both known at trace time
and large enough that the per-iteration dynamic-loop synchronization cost
dominates; a loop whose call sites already pass a small, fixed `n` (like
the reference implementation's own usage) has little or nothing to gain,
because it was barely paying the dynamic-loop tax to begin with.

**Cost.** The compiled NEFF for the static=True token-split variant was
1,922,353 bytes at production shape. A later opcode-level comparison
between this kernel and a further double-buffered variant built on top of
it found 51,376 `MATMUL` instructions and 51,376 `LDWEIGHTS` instructions
in both NEFFs — this session did not separately capture the equivalent
instruction count or NEFF size for the original, non-static
(`nl.fori_loop`) version of this same production-shape kernel, so a direct
byte-for-byte or instruction-count comparison of static vs. non-static was
not made; only that full unrolling requires the trip count to be fixed and
known at trace time, and that unrolling a loop with an unknown or much
larger trip count than ~37 was not tried. The other real cost paid every
time a new static variant was introduced was a correctness re-check on a
small CPU-reference shape before trusting any timing number from it,
because full unrolling changes the trace size and risks the unrolled
Python loop's indexing silently diverging from the dynamic loop's.

**How to detect it.** Profile a kernel's opcode mix (lesson 9) and look for
a high cross-engine-synchronization-primitive share. Then check whether the
kernel's inner loop structure uses a dynamic loop (`nl.fori_loop` or
equivalent) with a trip count that is both known at trace time and large
for this call site — if the same loop helper's other call sites in the
codebase pass a small trip count, that is a sign the dynamic-loop cost was
tolerable there but may not be here.

**What to do.**

- For a loop whose trip count is fixed and known at trace time and is
  large enough to matter, replace the dynamic loop (`nl.fori_loop`) with a
  trace-time Python `for` loop (full unrolling) and re-verify correctness
  on a small shape against a CPU reference before trusting any speed
  number — full unrolling changes the trace and is a real correctness
  risk, not just a performance knob.
- Do not apply this blindly to every loop: a loop whose trip count is
  already small, or unknown until runtime, is not where this lever has
  been shown to help.
- Once applied, re-measure end to end on the full production A/B (lesson
  10) before crediting it — this was one of the few levers in this session
  whose isolated win was later confirmed, not erased, in the full graph: a
  −11.08%/−11.16% device-time improvement standalone (norm-fused variant)
  and −10.25%/−10.24% (plain token-split variant), each reproduced at
  iters=5 and iters=10, with the device-execution-instruction count
  unchanged and the host-side gap difference negligible both times.

## 12. A correct, fully-fused NKI kernel can still be slower than the compiler's own default lowering

*Structured record: [`docs/nki-lessons/12-fused-kernel-loses-to-default-lowering.yaml`](./nki-lessons/12-fused-kernel-loses-to-default-lowering.yaml)*

**Symptom.** After exhausting every other identified lever for the
fused-MLP regression (tile width, cross-engine-handoff reduction via static
unrolling, explicit double buffering — lessons 10 and 11), the one
remaining idea was a deeper fusion: merge attention, its output projection,
both all-reduce collectives, both residual adds, and the MLP into a single
NKI trace per layer, removing the host-visible boundary between attention
and MLP entirely. The new kernel compiled, traced correctly at production
shape, and passed a real 4-rank correctness check against a CPU reference.

**Root cause.** A hand-fused, multi-stage kernel being numerically correct
does not make it faster than the compiler's own default lowering of the
same stages as separate, unfused operations. The new kernel
(`gen_attn_mlp_fused_kernel`: attention + o_proj + AR1 + residual1 + MLP +
AR2 + residual2 in one `@nki.jit`, with the two-program split axis changed
from KV-parallel to query-tile-parallel specifically to remove an
inter-program barrier) was correct (cos=1.000040, rel_l2=0.006781) and its
isolated, warm, post-compile call time (8.34–8.46ms/call) showed no sign of
a problem. But the only decision that matters — a full production
36-layer A/B against the day's default path with no custom attention or
MLP kernel at all, not against a previous, separately-fused kernel — found
it clearly slower on both axes: wall-clock median 2428.037ms → 2747.047ms
(+13.14%), device_ms_sum 16141.381ms → 19317.813ms (+19.68%). Unlike the
fused-MLP-only regression (lesson 9), no opcode-level profile of this
specific fused kernel was captured in this session, so the internal cause
of the slowdown (lost compiler-level scheduling freedom once the stages are
fused into one hand-written trace, a specific inefficiency in how the fused
kernel itself orchestrates its own cross-engine handoffs, or something
else) was not further isolated.

**How to detect it.** Passing a correctness gate (a real multi-rank launch
compared against a CPU reference) is necessary but not sufficient evidence
that a fused kernel is production-ready. An isolated, warm, post-compile
call time showing no sign of trouble is also not sufficient — it is exactly
the kind of number lesson 10 found could miss a real regression entirely.
The only decision that counts is a full production A/B (iters≥10) against
the default path with no custom kernel for either stage.

**What to do.**

- Do not ship a hand-fused kernel on correctness alone, and do not treat an
  isolated post-compile call time as evidence of a performance win or the
  absence of a regression.
- Run the full production A/B against the no-custom-kernel default before
  deciding.
- When it loses, the documented and defensible fallback is simply not using
  any custom kernel for that stage — which is what this session's
  production recommendation ended up being, after all four identified
  levers (tile width, cross-engine handoff reduction, double buffering,
  and this full attention+MLP fusion) were each tried against the full
  production graph and none beat the no-custom-kernel default.

## 13. Stale device-holding processes make the next device-touching task fail at init; preflight and process-group cleanup fix it

*Structured record: [`docs/nki-lessons/13-device-preflight-and-process-group-cleanup.yaml`](./nki-lessons/13-device-preflight-and-process-group-cleanup.yaml)*

This is not NKI-specific, but it cost a full SSM round trip in this session
and applies to any generic task runner invoked against reserved device
hardware.

**Symptom.** A device-touching task failed partway through a long
capacity-block session, with an error that had nothing to do with the
kernel code under test: a port-bind collision on the fixed default port
used by the task's own profiling server, caused by another job that was
still running concurrently on the same host.

**Root cause.** The generic JSON-driven task runner (`task_runner.sh`) had
no mechanism to check, before starting a step that touches the Neuron
device or a fixed network port, whether the device's cores or that port
were already held by another process — crashed, leftover, or simply still
running from an earlier step. Nothing failed until the colliding step
itself tried to bind, by which point a full SSM round trip had already been
spent.

**How to detect it.** A device-touching step fails with a port-bind or
device/engine-init-style error that has nothing to do with the kernel code
itself, on a host that has run multiple jobs across a session (especially
after a crashed or killed earlier run). Check which PIDs currently hold the
Neuron cores (`neuron-ls -j` on this stack) before assuming the kernel or
the test harness is at fault.

**What to do.** Add two permanent mechanisms to the task runner, both
verified on real hardware.

- **Device preflight.** A new top-level task-JSON field (`device_check:
  true`) that, before running any step, enumerates the PIDs currently
  holding the Neuron cores (`neuron-ls -j`) and fails immediately,
  reporting those PIDs by name, if any are found — deliberately with no
  pattern-matching auto-kill; deciding which process to keep or stop is
  left to a human.
- **Process-group isolation.** Each step's actual command runs in its own
  new process group (`setsid`), with a trap installed so that if the
  orchestrating script itself is interrupted or force-killed, only that
  one step's process group is collapsed — not other, unrelated work still
  running on the same host.
- Both branches of the preflight were exercised on real hardware: cores
  free (the check passes through transparently) and cores deliberately
  held (by running `nccom-test`, which the check correctly detected and
  refused, reporting the holding PID).

## 14. A square test shape can hide a weight-layout (transpose-orientation) bug that shape-checking alone would not catch

*Structured record: [`docs/nki-lessons/14-weight-layout-square-shape-hides-bug.yaml`](./nki-lessons/14-weight-layout-square-shape-hides-bug.yaml)*

**Symptom.** A newly-implemented MLP kernel (ported from an existing,
already-tuned NKI reference implementation's `linear()` pattern) compiled
without error and ran to completion, but its output — while matching the
expected scale — had essentially zero correlation with a CPU reference
(cos=−0.0004). Nothing in the compile or trace process flagged a problem.

**Root cause.** `linear()` (copied from the reference implementation)
assumes the standard `nn.Linear` `[out,in]` weight layout. The model's own
weight tensors are instead stored `[in,out]` — the exact layout the model's
plain-torch MLP already uses directly. Passing the `[in,out]` tensor to
code expecting `[out,in]` compiled and ran without any shape error, because
the verification shape used was D=1024, F=1024 — a *square* shape, whose
transpose has the identical `[1024,1024]` shape. A wrong-axis-order weight
bug cannot be caught by shape checking alone when the two axes being
swapped happen to be the same size; it can only surface as numerically
wrong output, which is what happened here (correct scale, zero correlation
— not a crash, not a shape mismatch, not a NaN).

**How to detect it.** A kernel passes every shape check, compiles cleanly,
and runs to completion, but its numerical output has the right order of
magnitude and near-zero correlation against a reference. If the kernel's
verification shape has any two axes of equal size, a transpose-direction
mismatch in an externally-supplied weight tensor is specifically a bug that
shape checking cannot surface at that shape, because the transpose of a
square tensor has the identical shape.

**What to do.**

- Fixed here by adding an explicit `.t().contiguous()` on the weight
  tensors before passing them to `linear()`. Re-verified correct on real
  hardware at the original small shape (cos=0.999958, rel_l2=0.004390) and,
  separately, at production shape in the full-scale A/B that followed
  (cos_vs_diffusers 0.99980–0.99982 for both the fused-kernel-off and
  fused-kernel-on configurations) — this specific layout bug did not
  resurface at the non-square production shape once fixed.
- Do not rely on shape-checking alone to catch a weight-orientation bug —
  assert or document the expected weight layout (`[out,in]` vs. `[in,out]`)
  explicitly at a kernel's entry point rather than trusting the caller's
  convention matches.
- Prefer a non-square verification shape when first validating a kernel
  that consumes an externally-supplied weight tensor, specifically because
  a square shape cannot surface a transpose-direction mismatch via a shape
  error.
- Always check numerical correctness (cosine similarity / relative L2
  against a CPU reference) before trusting any performance number from a
  kernel, even one that compiled and ran without error — that check, not
  the compiler, is what actually caught this bug.

## 15. The NKI compile cache keys a kernel on its entry function's source only

*Structured record: [`docs/nki-lessons/15-compile-cache-keys-entry-function-only.yaml`](./nki-lessons/15-compile-cache-keys-entry-function-only.yaml)*

**Symptom.** Two edited versions of an attention kernel timed exactly like the
unedited one. The edits were in helper functions that the kernel's entry
function calls, and all versions shared one persistent compile cache.

**Root cause.** `libtorch_neuronx_lite/nki/nki_cache.py` puts the entry
function's name and `inspect.getsource()` text into the cache key, with the
argument shapes, the grid and the tool versions. Helpers and module constants
are not in the key, so an edit there finds the old entry and the old kernel
runs. **Measured** on one kernel call (9472 queries, 9600 keys): the edited
source took 14.89 ms with the shared cache and 10.49 ms with its own; the
unedited kernel takes 14.80 ms.

**How to detect it.** A kernel edit that changes neither the time nor one
output bit. Run it again with an empty `NEURON_LIBTORCH_CACHE_ROOT`. This is a
common way to break measurement rule 8,
[prove the variant reaches the kernel](./neuron-measurement-method.md).

**What to do.**

- Name the cache directory by a hash of the kernel's source files, or start
  every version with an empty one.
- One fixed directory per side of an A/B is not enough when the candidate
  changes between runs, as it does in an optimization loop.
- Discard timings taken with a shared cache for edits outside the entry
  function: they describe the old kernel.

## 16. The NEFF compile-cache key hashes a module's source locations

*Structured record: [`docs/nki-lessons/16-neff-cache-key-includes-source-locations.yaml`](./nki-lessons/16-neff-cache-key-includes-source-locations.yaml)*

**Symptom.** Every Pod recompiled the same NKI kernels (about 17 minutes
each time) even though a persistent cache already held 26 compiled graphs
from an earlier Pod, and nothing in the kernel's own source had changed.

**Root cause.** The compile backend builds the cache key from the SHA-256 of
the compiled module's bytes, and those bytes embed each function's source
file path and line numbers, not only its text. A module compiled from one
checkout directory gets a different key than the identical module compiled
from another directory, or from the same directory with one unrelated
comment line added above the function. **Measured** (no device needed):
three trivially different source locations for the same function gave three
different keys; stripping the locations before hashing collapsed all three
to the same key.

**How to detect it.** A full recompile after a checkout move, a container
rebuild, or an unrelated comment-only edit, with no change to the compiled
instructions. Compile the same function from two directories and diff the
keys to confirm.

**What to do.**

- Compile from one fixed, shared path across every checkout meant to share
  a cache, or strip source locations from the module before it is hashed.
- Verify a locations-stripped build produces a NEFF the same size as the
  original before trusting it: an early attempt in this session produced
  NEFFs up to 41% larger for some graphs and was not used for any reported
  result.
- This is a different failure mode of the same cache as lesson 15: lesson 15
  under-keys (a real edit is invisible to the key), this one over-keys (an
  irrelevant path difference changes the key). Sharing a cache across two
  source versions of a kernel is unsafe either way — give each version its
  own cache root.

## 17. A busy Trn2 chip throttles in two stages

*Structured record: [`docs/nki-lessons/17-trn2-two-stage-power-throttle.yaml`](./nki-lessons/17-trn2-two-stage-power-throttle.yaml)*

**Symptom.** A single attention kernel, repeated on the same inputs within
one process, got steadily slower over about 3.5 minutes. Separately, a
20-second untimed warm-up — added specifically to clear an earlier,
faster-settling throttle effect — did not stop clip times from climbing for
several more minutes before leveling off.

**Root cause.** The chip throttles in two independent stages. The first
settles within roughly 20 seconds; a short warm-up clears only this one.
The second is a power budget averaged over a multi-minute window (something
between one and four minutes fit the data) that only becomes visible once
the chip has been kept busy, back to back, for several minutes. **Measured**
by sampling the chip's own sysfs state once a second through a sustained
run: the driver's reported throttle reason changes from `power_4` to
`power_3` at the exact moment the second slowdown begins, the two
temperature-named throttle reasons never have any share of the samples, and
the temperature reading is flat and peaks *before* the slowdown starts, not
during it — this is a power budget, not a thermal effect. Once settled,
mean power on the hotter die sits at 100.0–100.1% of budget; in the first
two minutes it runs 111–113% over budget, and the slowdown is exactly that
overage being given back.

**How to detect it.** Run clips back to back with no pause for at least
several minutes while sampling the throttle-reason and power fields under
`/sys/class/neuron_device` once a second. A clip-time curve still rising
after the first stage has settled, together with a throttle reason changing
from `power_4` to `power_3` and a flat or falling temperature reading at the
same moment, is this second stage.

**What to do.**

- Measure the cost of a busy chip over a continuous run of at least five to
  ten minutes, drop the samples from the settling window (about three
  minutes in this session), and report mean power alongside the time. See
  measurement-method rule 9 in
  [`docs/neuron-measurement-method.md`](./neuron-measurement-method.md).
- A short warm-up plus a brief timed loop measures the first throttle stage
  only; every per-request cost measured this way in this session came out
  about 15% lower than the true cost of the same work on a continuously busy
  chip.

## 18. The Neuron driver has undocumented, settable performance profiles

*Structured record: [`docs/nki-lessons/18-undocumented-performance-profiles.yaml`](./nki-lessons/18-undocumented-performance-profiles.yaml)*

**Symptom.** A busy, power-limited chip's clip time differed by more than
any recent kernel change had produced, depending on a setting that is not
part of the Neuron SDK's documented configuration surface and is not reset
between jobs.

**Root cause.** The driver exposes up to 256 "performance profile" numbers
through its firmware (16 were listed as available on the tested chip); the
default is 0, and a read-only sysfs file reports whichever one is currently
active. A profile is changed with an ioctl on the device node, takes about
74 seconds to take effect, is refused while any process holds the device,
and otherwise needs no special privilege — any container with access to the
device can change the profile for whichever job uses the chip next, and the
change persists through a later runtime start. What each numbered profile
actually does is not in the driver's own source and is not documented by
AWS.

**How to detect it.** Read the current-profile sysfs file before trusting a
comparison between two benchmark runs on the same chip, especially across
jobs or containers — a profile set by an earlier job silently carries over,
and nothing else in the stack reports it.

**What to do.**

- Record the current performance profile with every benchmark result, and
  check or force it to 0 at the start of a job that has not deliberately
  chosen otherwise.
- **Measured**, seven alternating runs comparing profile 0 against profile
  2 on a busy, settled chip: profile 2 measured faster at two clip lengths,
  both 95% confidence intervals excluding zero (see measurement-method rule
  10 in [`docs/neuron-measurement-method.md`](./neuron-measurement-method.md)),
  with every output bit-identical between profiles. Mean power under
  profile 2 still sits at 99–100% of budget, so the profile is not
  bypassing the power limit of lesson 17 — it does more useful work per
  watt within the same budget.
- Exploratory single runs at other profile numbers were all worse than
  profile 2 for this workload, so the better number is not predictable from
  the profile index alone and has to be measured for the workload at hand.
  Reset to profile 0 after use, and never set a profile while another job
  may be running on the same chip.

## 19. A matmul's energy depends on the values of its operands

*Structured record: [`docs/nki-lessons/19-matmul-energy-depends-on-operand-values.yaml`](./nki-lessons/19-matmul-energy-depends-on-operand-values.yaml)*

**Symptom.** After lesson 17 made clear that a busy chip's clip cost tracks
its energy use rather than its instruction count, reducing the bytes moved
by a kernel — the lever expected to matter most — did not reduce clip time
by as much as expected.

**Root cause.** **Measured**, a component-level energy breakdown of a
matmul call: about 60% of a matmul's energy depends on the values that move
through it (all-zero operands cost about 60% less energy than typical
operands), while reading from HBM is only 5–7% of the energy of an MLP
matmul and about 0.2% of an attention matmul; loading the stationary
operand is about 1%, and an exponential costs no more than a copy. Operand
values, not bytes moved, are the dominant factor on this chip at this power
limit.

**How to detect it.** Before assuming a kernel-level byte-count reduction
will measurably cut a busy chip's energy, get an energy breakdown by
component (HBM read, stationary-operand load, the matmul itself, elementwise
ops) for the kernels actually in the critical path, rather than assuming a
breakdown from a different kernel or chip generation applies.

**What to do.**

- Treat "fewer matmuls" (not "fewer bytes") as the primary energy lever on
  this chip at this power limit once the breakdown confirms HBM reads are a
  small share of the total.
- Budget time for the breakdown itself before starting a bytes-focused
  optimization — it can rule out the lever you planned to pull.

## General-purpose optimization know-how

The items below are methodology, not Neuron facts — each generalizes beyond
this repository's own examples, and to our knowledge none of them is already
covered, even partly, by [Neuron Agentic Development](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-agentic-development/index.html)'s
own skills (`neuron-nki-writing`, `neuron-nki-debugging`, `neuron-nki-profiling`,
`neuron-nki-profile-querying`, `neuron-explorer-profile-schema`, and related
agents) — that catalogue is the place for how to write, debug, and profile an
NKI kernel in general; this list is deliberately short and only holds what
that catalogue does not say. The machine-readable form of this list, with an
id and evidence pointers for each item, is
[`docs/nki-lessons/general-purpose-knowhow.yaml`](./nki-lessons/general-purpose-knowhow.yaml).

1. **Prove transfer before tuning further** (`gok-01`). Before investing more
   effort in a kernel-level change, prove that its isolated micro-benchmark
   win actually transfers to the full model, measured end to end with the
   same A/B you will report. A win that does not transfer is not a win. See
   lesson 7.
2. **Check the gap against the spec before believing a floor** (`gok-02`).
   Before accepting a measured "floor" as a real hardware limit, check the
   gap against the vendor-quoted spec for that resource. A gap of two or
   more orders of magnitude is a sign the benchmark method, not the
   hardware, is the bottleneck. See lesson 1.
3. **Poison the buffer before trusting a write's bandwidth** (`gok-03`).
   Before trusting a measured write/mutation bandwidth, poison the
   destination buffer and read it back through every path the real caller
   will actually use. An unchanged poison value means the write was never
   visible, however good the bandwidth number looks. See lesson 2.
4. **Profile the engine before redesigning the access pattern** (`gok-04`).
   Before redesigning a memory access pattern to chase a bandwidth number,
   capture a device-level profile and read which hardware engine actually
   executed the operation — a write assumed to be on the fast path was found
   routed through the slow, GPSIMD-driven software DMA path by default. See
   lesson 5.
5. **Preflight required variables before using paid or reserved hardware**
   (`gok-05`). Before sending a job to paid or reserved hardware, confirm
   that every environment variable its commands require will actually be
   set — do not trust a task definition's own "defaults" unless you have
   read the runner's source and confirmed it is applied. See lesson 8.
6. **When the graph boundary looks clear, profile opcodes before re-tuning
   the same lever again** (`gok-06`). Once a device-exec-count/host-gap diff
   finds no sign of extra work at the compiled-graph boundary, capture an
   opcode-level profile and compare the compute-opcode share against the
   sync-primitive opcode share (normalized against the sum of every
   opcode's own active time) — a low compute share and a high
   sync-primitive share may indicate a synchronization-heavy kernel worth
   investigating as a different bottleneck, though not proof that DMA
   engine choice or chunk size are ruled out. Observed on one kernel in
   this session. See lesson 9.

## Appendix: baseline numbers from this session

For calibration, not as a target to reproduce exactly (hardware, model weights,
and surrounding stack all affect the absolute numbers):

- One full "gen" forward pass of a 36-layer, tensor-parallel-degree-4 video
  diffusion transformer, on a single `trn2.3xlarge`, measured **1858–1869 ms**
  across two separate instances after four purely host-side fixes (replacing a
  pickled broadcast of large tensors with a real tensor broadcast; caching
  per-generation constants that do not change across denoising steps;
  deduplicating redundant per-token embedding compute that was recomputing an
  identical result once per token instead of once per unique value; and keeping
  an all-reduce in BF16 instead of upcasting to FP32). This was a **32.7%**
  reduction from the session's own starting baseline of ~2761.6 ms. Most of
  these changes are claimed to be bit-identical to the unoptimized output. The
  BF16 all-reduce change is not claimed to be bit-identical; it was checked
  separately by argmax agreement (1.0) and output-logit cosine similarity
  (~0.9998) against the FP32-upcast version.
- After those host-side fixes, device-side execution time for the model's 35
  steady-state layers stayed fixed at **44.2 ms/layer** regardless of which
  flag combination was tried — about 3.2x a theoretical achievable-latency
  estimate for that layer (an internal calculation, not independently
  re-derived here). This is the floor that
  the kernel-fusion work in lessons 1–7 and 9 was aimed at, and it did not
  move in this session: every fused-MLP kernel variant tried was slower end
  to end than the unfused baseline.
- **Narrowed, not closed.** A production device-execution-trace diff and a
  follow-up opcode-level profile (lesson 9) found no sign of extra work
  inserted at the compiled-graph/kernel boundary, and found the fused
  kernel's opcode profile spends roughly 58% of its summed instruction-time
  budget on `EVENT_SEMAPHORE` cross-engine synchronization against roughly
  24% for real matmul work (vs. roughly 9%/62% for the unfused default
  path). We infer this points at the fused kernel's own synchronization
  pattern as the likely driver, but this is an inference, not a proof — the
  device-profile's own total-time-increase percentage did not fully
  reconcile with the separately-measured wall-clock regression, and neither
  DMA engine choice nor chunk size is positively ruled out, only not shown
  to help at the one setting of each that was tried. **Open:** reducing the
  number of synchronization points the fused kernel's own DMA orchestration
  issues (coarser tiles, fewer per-layer calls) was identified as the next
  lever to try, but was not attempted in this session.
