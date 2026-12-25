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
schema-validated shape. Every number in lessons 1–9 below has a matching
evidence entry in that directory; the appendix is the one exception — its
figures are summary/derived numbers rather than single lesson evidence
entries, and it says explicitly which parts are internal estimates rather
than independently re-derived measurements. If you add a new number to this
document, add or update its record under `docs/nki-lessons/` first (see
[`docs/nki-lessons/README.md`](./nki-lessons/README.md)).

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
