# Docs — planned layout

This directory holds cross-cutting documentation that applies across more
than one example or architecture. It mirrors the role of `docs/` in
[awslabs/awsome-distributed-ai](https://github.com/awslabs/awsome-distributed-ai)
(for example, its [EFA cheatsheet](https://github.com/awslabs/awsome-distributed-ai/blob/main/docs/efa-cheatsheet.md)),
but scoped to AWS Neuron.

## What this directory does not repeat: NAD

NAD is [Neuron Agentic Development](https://github.com/aws-neuron/neuron-agentic-development)
([documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-agentic-development/index.html)),
the AWS Neuron team's own catalogue of agent skills and agents for Neuron work:
`neuron-nki-writing`, `neuron-nki-debugging`, `neuron-nki-profiling`,
`neuron-nki-profile-querying`, `neuron-explorer-profile-schema`, and
`neuron-nki-docs` (the Trainium architecture and NKI API references), among others.

Every document here records only what NAD does not already cover: lessons
measured on real hardware, measurement methodology, and the reasons behind
choices in this repository's examples. Before adding an item, search the NAD
skills for it; if NAD covers it, even partly, link to the NAD page instead of
restating it.

Nothing under this directory is final; the list below is a plan, not a
commitment to a specific name or scope.

| Planned document | Purpose |
| --- | --- |
| [`model-support-policy.md`](./model-support-policy.md) | Why this repository does not host model definitions or operator implementations, and where they belong instead. Exists today. |
| [`nki-optimization-lessons.md`](./nki-optimization-lessons.md) | Pitfalls from a real-hardware NKI optimization session on Trainium2 (benchmark-sync artifacts, buffer-aliasing visibility, matmul/DMA hardware constraints, kernel-level collective bandwidth, SSM task-runner gotchas), each with symptom/root cause/detection/fix. Exists today, with a machine-readable twin in [`nki-lessons/`](./nki-lessons/) and a companion skill at [`skills/neuron-nki-pitfalls`](../skills/neuron-nki-pitfalls/SKILL.md). |
| [`neuron-measurement-method.md`](./neuron-measurement-method.md) | The measurement methodology those lessons' own numbers were held to (full-graph A/B, reconciling parts against the whole, tiny-sync timing, and more), written up separately so it can later become a tool. Exists today, with a machine-readable twin in [`neuron-measurement-method/`](./neuron-measurement-method/). |
| `neuron-sdk-compatibility.md` | A running table of which examples were last verified against which Neuron SDK release, used to apply the "stale" rule in [AGENTS.md](../AGENTS.md). |
| `efa-on-trainium.md` | EFA tuning notes specific to Trainium/Inferentia instances, cross-linking to the generic EFA guidance in `awslabs/awsome-distributed-ai` rather than repeating it. |
| `capacity-block-and-spot.md` | Notes on using EC2 Capacity Blocks and Spot capacity for Trainium node groups, referenced from `architectures/amazon-eks`. |

As `architectures/`, `examples/`, `validation/`, `observability/`, and
`micro-benchmarks/` grow beyond the current skeleton, add documents here
only when the content is genuinely cross-cutting — documentation specific
to one example belongs in that example's own `README.md`.
