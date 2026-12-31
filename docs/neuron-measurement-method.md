# Neuron measurement method: how to trust a number from real hardware

This document is the measurement methodology behind every number in
[`docs/nki-optimization-lessons.md`](./nki-optimization-lessons.md) — not
another pitfall catalogue, but the rules that catalogue's own numbers were
held to, written up separately so they can be read, checked, and eventually
automated on their own. It comes from the same real-hardware optimization
session on a `trn2.3xlarge` (logical-core config
`NEURON_LOGICAL_NC_CONFIG=2`, tensor-parallel degree 4) as the lessons
document.

This is not an introduction to NKI, `neuron-explorer`, or profiling in
general — see the [AWS Neuron NKI
documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html)
and [Neuron Agentic
Development](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-agentic-development/index.html)'s
own skills for that. This document only states the methodology rules this
session's measurements followed, each backed by a concrete instance where
following (or, before it was adopted, *not* following) the rule changed the
conclusion.

Numbers below are labelled **measured** or **quoted** with the same
convention as the lessons document. The machine-readable twin of every rule
below is under [`docs/neuron-measurement-method/`](./neuron-measurement-method/)
— one YAML record per rule, in the same shape (hardware `tested_on`,
software `versions`, evidence with a sync method and a pointer) as
[`docs/nki-lessons/`](./nki-lessons/), with `related` fields that point back
to the specific lesson(s) that rule's evidence lives in.

## The rules

1. **Decide only with a full-graph A/B.** Run the production graph end to
   end, at `iters>=10`, with correctness checked and passed *before* any
   timing number from that run is trusted, with every configuration
   variable held identical except the one flag under test, and compared
   against the default path with no custom kernel at all — not a previous
   version of your own kernel. An isolated kernel-level or single-call
   micro-benchmark number is a hypothesis about direction, never the
   decision. See [`docs/neuron-measurement-method/01-full-graph-ab-decides.yaml`](./neuron-measurement-method/01-full-graph-ab-decides.yaml)
   and lessons [10](./nki-optimization-lessons.md#10-isolated-single-kernel-benches-overstate-a-kernels-production-share-and-its-gains)
   and [12](./nki-optimization-lessons.md#12-a-correct-fully-fused-nki-kernel-can-still-be-slower-than-the-compilers-own-default-lowering).
2. **Report wall-clock and device-time sum separately**, alongside the
   device-execution-instruction count (which must come out *equal* between
   the baseline and candidate run) and the host-side gap (wall-clock minus
   device time). Do not assume the device-time percentage and the
   wall-clock percentage will agree just because they come from the same
   run — in this session they did not, by a measurable and still-unreconciled
   margin. See [`docs/neuron-measurement-method/02-report-device-and-wallclock-separately.yaml`](./neuron-measurement-method/02-report-device-and-wallclock-separately.yaml)
   and lesson [9](./nki-optimization-lessons.md#9-a-flat-device-exec-counthost-gap-diff-clears-the-graph-boundary-profile-opcodes-to-find-a-synchronization-heavy-kernel).
3. **Reconcile the parts against the whole.** Before reporting an isolated
   per-op number as a share of a larger, independently-known total,
   multiply it out (per-call time times real call count) and check it
   against that total. If it already exceeds the total it is supposed to
   be a fraction of, the isolated number is the one that is wrong, not the
   total. See [`docs/neuron-measurement-method/03-reconcile-parts-against-whole.yaml`](./neuron-measurement-method/03-reconcile-parts-against-whole.yaml)
   and lesson [10](./nki-optimization-lessons.md#10-isolated-single-kernel-benches-overstate-a-kernels-production-share-and-its-gains).
4. **Sync cost: use a tiny-sync timing method, not a full readback.** A full
   `.cpu()` readback of a large output tensor can cost milliseconds by
   itself and dominate the number you are trying to measure — in this
   session it was mistaken for a real hardware bandwidth wall for most of
   a session. Force device completion with the smallest possible readback
   (a `[1,1]`-element slice) instead, and name the sync method on every
   reported number. See [`docs/neuron-measurement-method/04-tiny-sync-not-full-readback.yaml`](./neuron-measurement-method/04-tiny-sync-not-full-readback.yaml)
   and lesson [1](./nki-optimization-lessons.md#1-a-full-readback-can-look-like-an-hbm-bandwidth-wall).
5. **Every claim carries a command id, raw output, and versions.** A number
   is not a result until someone else could find the exact run that
   produced it (a command id or task-definition filename), read the raw
   output it was taken from (not a paraphrase), and see the hardware and
   software versions it ran on. See
   [`docs/neuron-measurement-method/05-every-claim-carries-command-id-and-versions.yaml`](./neuron-measurement-method/05-every-claim-carries-command-id-and-versions.yaml).
6. **Device preflight and process-group cleanup.** Before a step that
   touches the device or a fixed port, check for holding PIDs and fail
   fast by name — never auto-kill by pattern match. Isolate each step's
   command into its own process group so an interrupted run only cleans up
   after itself. See [`docs/neuron-measurement-method/06-device-preflight-and-process-group-cleanup.yaml`](./neuron-measurement-method/06-device-preflight-and-process-group-cleanup.yaml)
   and lesson [13](./nki-optimization-lessons.md#13-stale-device-holding-processes-make-the-next-device-touching-task-fail-at-init-preflight-and-process-group-cleanup-fix-it).
7. **An undeclared output or mutation is invisible to the caller.** Before
   trusting a write/mutation bandwidth number, declare the aliasing
   explicitly and confirm the write is visible through every path the real
   caller uses (pre-poison the destination, read it back) — a mutation the
   default calling convention does not declare can be invisible to the
   caller no matter how good the bandwidth number looks. See
   [`docs/neuron-measurement-method/07-declare-aliasing-before-trusting-bandwidth.yaml`](./neuron-measurement-method/07-declare-aliasing-before-trusting-bandwidth.yaml)
   and lesson [2](./nki-optimization-lessons.md#2-an-undeclared-in-place-write-is-invisible-to-the-caller).
8. **Prove the variant reaches the kernel.** Before reading an A/B of two
   kernel variants selected by a flag, run one variant that is wrong on
   purpose and check that its output differs from the baseline: a variant
   that never reached the compiled kernel is bitwise equal and just as
   fast, which looks exactly like an exact change that gained nothing. See
   [`docs/neuron-measurement-method/08-prove-the-variant-reaches-the-kernel.yaml`](./neuron-measurement-method/08-prove-the-variant-reaches-the-kernel.yaml).
9. **Localize a host gap by instrumenting the real call boundary.** When
   wall-clock exceeds device-profiled busy time by a wide margin, do not
   guess at where it goes: bracket every stage of the call boundary you
   suspect (input dispatch/broadcast, the per-call dispatch/wait loop, the
   final device-to-host readback) with timestamps gated by a flag that is a
   no-op when unset, and sum those stages against the independently-known
   wall-clock figure. If the instrumented span does not already account for
   the full figure, say so: the remainder lies outside the instrumented
   boundary, most likely in the surrounding caller or benchmark-harness
   code. A partial localization that correctly rules out a file, inside a
   fixed time budget, is a complete result on its own — it is not an
   unresolved investigation. This rule, and the evidence behind it, comes
   from a separate profiling session on a different model stack than rules
   1–8 above (a multi-layer transformer-style model under tensor-parallel
   inference on the native `libtorch_neuronx_lite` backend, on the same
   instance type and Neuron SDK release); it is included here because it
   extends the same methodology to a host-side question that rules 1–8 do
   not cover on their own. See
   [`docs/neuron-measurement-method/09-localize-host-gap-by-instrumenting-call-boundary.yaml`](./neuron-measurement-method/09-localize-host-gap-by-instrumenting-call-boundary.yaml).
   The same separate session also produced an independent confirmation of
   rule 1 from a different stack, recorded as an additional evidence item
   on [`01-full-graph-ab-decides.yaml`](./neuron-measurement-method/01-full-graph-ab-decides.yaml):
   a Vector-Engine instruction with a 56.5–57.0% active-time share of one
   layer's execution window, removed by a verified-correct rewrite, produced
   no speedup on two independent full-graph A/Bs on real hardware.
10. **Measure a busy chip's cost over sustained load, and drop the settling
    window.** Before reporting the cost of a workload meant to run
    continuously, measure it over a continuous run of at least five to ten
    minutes on the target chip, discard the samples from the initial
    settling window, and report the settled mean power for that window
    alongside the time. A single isolated request, or a warm-up shorter than
    the chip's slower throttle stage, measures a cooler, unrepresentative
    chip state: every per-request cost measured on a single, isolated
    request in this session came out about 15% lower than the true cost of
    the same work measured on a continuously busy chip. See
    [`docs/neuron-measurement-method/12-busy-chip-needs-sustained-load.yaml`](./neuron-measurement-method/12-busy-chip-needs-sustained-load.yaml)
    and lesson [17](./nki-optimization-lessons.md#17-a-busy-trn2-chip-throttles-in-two-stages).
11. **Never call a result faster, cheaper, or a gain from one run per
    side.** Require at least three independent repetitions of both the
    baseline and the candidate, interleaved in alternating order rather
    than run back to back, and compute a two-sided Welch's t-test 95%
    confidence interval on the difference. Only claim a gain when that
    interval excludes zero, and report the interval itself, not only a
    median and a range — one comparison in this session looked like a gain
    under a weaker reporting method but produced an interval that included
    zero once measured this way, and a gain was correctly not claimed. See
    [`docs/neuron-measurement-method/13-alternating-runs-and-welch-interval.yaml`](./neuron-measurement-method/13-alternating-runs-and-welch-interval.yaml)
    and lesson [18](./nki-optimization-lessons.md#18-the-neuron-driver-has-undocumented-settable-performance-profiles).
12. **An accuracy gate must not float with the candidate's own output.**
    When a gate is stated as "no worse than K times a reference
    implementation's own error," recompute that reference fresh from a
    fixed external source every time the gate is checked — never from the
    candidate's own current best or a prior round's output, either of
    which can itself have moved since the gate was last satisfied. A gate
    computed this way in this session silently widened round over round
    before it was caught. See
    [`docs/neuron-measurement-method/14-accuracy-gate-must-not-float.yaml`](./neuron-measurement-method/14-accuracy-gate-must-not-float.yaml).

## Toward a tool

None of the seven rules above were automated in this session — every one
was applied by a person (or an agent) remembering to apply it, by reading
this document or the lessons it distills from. That is exactly the gap a
tool could close. A harness built around this methodology would need, at
minimum, these pieces:

| Step | Input | Output | Which rule it enforces |
| --- | --- | --- | --- |
| Correctness gate | candidate kernel, CPU/reference implementation, a small *and* a non-square test shape | pass/fail (cosine similarity / relative L2 against the reference) | precondition for rule 1; the non-square shape requirement comes from a related lesson ([14](./nki-optimization-lessons.md#14-a-square-test-shape-can-hide-a-weight-layout-transpose-orientation-bug-that-shape-checking-alone-would-not-catch)) |
| Device preflight | none (reads `neuron-ls -j` or equivalent) | pass, or a fail with the holding PID(s) named | rule 6 |
| Tiny-sync timing primitive | a compiled call, a device-resident output tensor | warm-median latency, with the sync method (`tiny-readback`) recorded alongside the number automatically | rule 4 |
| Production A/B runner | baseline flag state, candidate flag state, `iters`, the correctness gate's pass/fail | wall-clock, device-time sum, device-execution-instruction count, host gap — refusing to report a delta if the correctness gate failed or if `iters<10` | rules 1 and 2 |
| Reconciliation check | an isolated per-op number, an independent whole-graph total for the same scope (when one exists) | pass, or a flagged contradiction (isolated number exceeds the whole) | rule 3 |
| Evidence recorder | every number produced by the steps above | one record per claim in the schema `docs/nki-lessons/schema.json` / `docs/neuron-measurement-method/schema.json` already define — command id, raw output, versions, sync method — with no manual transcription step | rule 5 |
| Aliasing check | a mutating kernel, a caller-owned destination buffer | pass/fail (pre-poison with `NaN`, read back through every path the real caller uses) | rule 7 |

Each row is independent of the others and could be built and tested on its
own; the production A/B runner and the evidence recorder are the two most
valuable to build first, since every other rule in this document only
matters once a number is about to be reported, and those two steps are
where that reporting actually happens.
