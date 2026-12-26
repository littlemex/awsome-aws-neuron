---
name: neuron-nki-pitfalls
description: Checklist and pointers to known NKI/Trainium2 optimization pitfalls (benchmark-sync artifacts, buffer-aliasing visibility, eager-dispatch limits, matmul/DMA hardware constraints, kernel-level collective bandwidth, opcode-level sync-bound-kernel diagnosis, SSM task-runner gotchas) collected from a real-hardware debugging session, with a machine-readable record per lesson. Use before trusting any NKI kernel benchmark number, before claiming a write/read bandwidth measurement, before redesigning a memory access pattern, or before launching an optimization session on a Capacity Block or other reserved Trainium hardware.
---

# Neuron NKI pitfalls

This skill packages [`docs/nki-optimization-lessons.md`](../../docs/nki-optimization-lessons.md)
(the prose lessons) and [`docs/nki-lessons/`](../../docs/nki-lessons/) (the
machine-readable record per lesson, plus a benchmark-result template, a
verified-environment-row template, and a short general-purpose know-how list)
for agent use, together with
[`docs/neuron-measurement-method.md`](../../docs/neuron-measurement-method.md)
and [`docs/neuron-measurement-method/`](../../docs/neuron-measurement-method/)
(the measurement methodology those lessons' own numbers were held to, as its
own set of rule records, including a "toward a tool" sketch of what a
harness built around this methodology would need). It is not an
introduction to NKI or to Neuron Agentic Development (NAD) — for that,
follow NAD's own skills (`neuron-nki-writing`, `neuron-nki-debugging`,
`neuron-nki-profiling`, `neuron-nki-profile-querying`,
`neuron-explorer-profile-schema`) linked from the prose document. This skill
is only the pitfall list, the measurement methodology, and the rule for
trusting a number.

## Before trusting any NKI benchmark number

Run this checklist before writing a bandwidth/latency number into a PR, an
issue, a design doc, or a decision ("ship this" / "abandon this") anywhere in
this repository or a downstream project:

1. **Read [`docs/nki-optimization-lessons.md`](../../docs/nki-optimization-lessons.md)
   in full** if you have not already this session. It is short; re-reading it
   is cheaper than re-discovering lesson 1 (readback-sync bandwidth illusion)
   or lesson 2 (undeclared-alias invisible write) from scratch. If you are
   about to decide whether a kernel-level change ships, also read
   [`docs/neuron-measurement-method.md`](../../docs/neuron-measurement-method.md)
   — it is the methodology those lessons' own numbers were held to, not a
   restatement of them.
2. **State the sync method.** A timing number must say whether device
   completion was forced with a tiny (`[1,1]`-scale) readback, a full-buffer
   readback, or read from a device-level profile. A full-buffer readback
   number is not a bandwidth number unless the readback window itself was
   separately isolated and subtracted — see lesson 1 and
   `docs/nki-lessons/benchmark-result.schema.json`'s `sync_method` field.
   **Refuse to quote a number whose sync method is not stated.**
3. **If the number is about a write into a caller-owned buffer**, confirm the
   write is actually visible to the caller (poison the buffer with `NaN`,
   read it back through every path the real caller uses — lesson 2) before
   trusting any bandwidth derived from it. An undeclared mutation is not
   visible through `wrap_nki`'s default calling convention.
4. **If the number came from an isolated kernel micro-benchmark**, re-measure
   the same change end to end on the full model before reporting the
   isolated number as the result (lessons 7, 10, and 12). State both numbers
   if they differ; do not report only the more favorable one, and never
   decide to ship or abandon a change on the isolated number alone — the
   full-graph A/B must run at `iters>=10`, with correctness checked first,
   against the default path with no custom kernel at all, not against your
   own previous kernel version.
5. **Check the gap against the hardware's quoted spec.** A measured "floor"
   that is two or more orders of magnitude below a vendor-quoted peak
   (HBM bandwidth, collective bandwidth) may be a measurement artifact
   rather than a real hardware limit — go check before writing up the floor
   as a finding (lesson 1). A large gap against a framework-level baseline
   is not automatically a measurement artifact either (lesson 6's gap was
   real, just not reconciled byte-for-byte) — the gap is a reason to check
   both sides' byte count and sync method, not a verdict in itself.
6. **Record the hardware and software versions.** Every lesson record in
   `docs/nki-lessons/*.yaml` carries `tested_on` (instance type, NeuronCore
   generation, LNC, TP degree) and `versions` (Neuron SDK components, torch,
   the runtime actually in use, the OS/AMI). Read these from your own session
   (device logs, `pip`/venv output, `neuronx-cc --version`) — never guess a
   version. If you are recording a new number, fill the same fields; see
   `docs/nki-lessons/_template.yaml` and `benchmark-result-template.yaml`.
7. **For a kernel-level regression, rule out the graph boundary before
   blaming the kernel's internals, then profile opcodes, not just DMA
   engine or chunk size.** Diff a production device-execution trace OFF vs
   ON: if the device-execution-instruction count and host-side gap both
   stay flat while device time alone grows by roughly the regression, the
   cause is inside the kernel. Then capture an opcode-level profile and
   compare the compute-opcode share against the sync-primitive
   (`EVENT_SEMAPHORE`) share, normalized against the sum of every opcode's
   own active time — not `total_exec_time` (lesson 9). Do not re-tune DMA
   engine choice or chunk size again once this shows the kernel is
   sync-bound.
8. **If a kernel is correct and its own isolated call time looks fine**,
   that is still not evidence it is production-ready (lesson 12) — the
   full-graph A/B is the only check that counts, and a square (or
   otherwise axis-ambiguous) verification shape cannot be trusted to catch
   a weight-layout/transpose-orientation bug by itself (lesson 14).

## Before launching an optimization session on reserved hardware

- **Preflight the device before a device-touching step**, not just
  environment variables: check for processes already holding the Neuron
  cores or a fixed port the step needs, and fail fast by name rather than
  discovering the collision deep inside the step (lesson 13).
- **Preflight every required environment variable** before sending a task to
  the instance, especially over something like AWS SSM Run Command where a
  failure can cost many minutes of round trip before it even reaches the
  remote shell. A task-definition JSON's own `"env"`/defaults block may be
  documentation only — verify by reading the runner's source, not by
  assuming the schema implies behavior (lesson 8).
- **Do not leave the reserved accelerator idle** while debugging or writing
  up a finding. Queue the next measurement or rerun before spending time on
  analysis.
- **Keep one independently-auditable record per run** (an opaque job/command
  id, or a result-file hash) for any claim that a measurement happened on
  real hardware.

## Adding a new lesson or number

When you find a new pitfall, or add a number to an existing lesson:

1. Copy `docs/nki-lessons/_template.yaml` to a new `NN-slug.yaml` and fill
   every field — `tested_on`, `versions`, and every `evidence` item's
   `how_measured`/sync method are not optional. Write `"unknown"` for
   anything not in your sources; never guess.
2. If the number is a standalone timing/bandwidth result, also fill
   `docs/nki-lessons/benchmark-result-template.yaml`'s shape (inline in the
   lesson's `evidence` list, or as its own record if it is large/independent
   enough to deserve one).
3. Validate: `pip install pyyaml jsonschema && python3 docs/nki-lessons/validate.py`.
   This script has no hardware dependency; it only checks the record's shape.
4. Add a short pointer to the prose document
   (`docs/nki-optimization-lessons.md`) from the new record, and vice versa.
5. Only add to `docs/nki-lessons/general-purpose-knowhow.yaml` if the item
   generalizes beyond this specific lesson/repository and is not already
   covered by a NAD skill — keep that list short.
6. If what you found is a rule about *how to measure*, not a pitfall about
   *what went wrong* in one kernel, it may belong in
   `docs/neuron-measurement-method/` instead (or as well) — copy its
   `schema.json`'s shape, add a pointer from
   `docs/neuron-measurement-method.md`, and validate with
   `python3 docs/neuron-measurement-method/validate.py`.

**Refuse to add a lesson or quote a number that lacks a sync method or a
versions block.** A record that honestly says `"unknown"` for a field it
could not determine is acceptable; a record that omits the field, or a number
with no stated sync method, is not.
