# NKI lessons — machine-readable records

This directory holds the structured, machine-readable twin of
[`../nki-optimization-lessons.md`](../nki-optimization-lessons.md): one YAML
record per pitfall, in a fixed shape, so an agent (or a script) can look up a
lesson's hardware/version context and evidence without re-reading prose.

## What is here

| File | Purpose |
| --- | --- |
| `schema.json` | JSON Schema every `NN-slug.yaml` lesson record must validate against. |
| `_template.yaml` | Blank lesson record; copy it to start a new lesson. |
| `NN-slug.yaml` (e.g. `01-readback-sync-bandwidth-illusion.yaml`) | One lesson record each, numbered in the same order as the prose document's sections. |
| `benchmark-result.schema.json` / `benchmark-result-template.yaml` | The shape for a single timing/bandwidth number — `what_was_timed`, `sync_method`, reps, warm/cold, median, baseline, a pointer. Any number quoted in this repository's NKI docs should trace back to a record in this shape (inline in a lesson's `evidence` list, or as a standalone file if the result is large/independent enough to deserve one). |
| `verified-environment-row-template.md` | A blank row in the same shape as the `## Verified environment` table [AGENTS.md](../../AGENTS.md) already requires of every example README — so a lesson and an example's verified run can point at the same evidence instead of describing the environment twice. |
| `general-purpose-knowhow.yaml` / `general-knowhow.schema.json` | The short list of methodology items (not Neuron-specific) distilled from the lessons here — kept separate from the lessons themselves and from anything [Neuron Agentic Development](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-agentic-development/index.html) already covers. |
| `validate.py` | Validates every record here against its schema. Run in CI (`.github/workflows/nki-lessons-validate.yml`) on every PR that touches this directory. |

## Adding a lesson

1. Copy `_template.yaml` to `NN-your-slug.yaml` (next free number).
2. Fill every field. Read the real hardware/software versions from your own
   sources (device logs, `pip freeze`-style output, `neuronx-cc --version`,
   the DLAMI/venv path). If a value is not in your sources, write
   `"unknown"` — never guess.
3. Every number in `evidence` must say how it was measured, and a timing or
   bandwidth number must name its sync method (`tiny-readback`,
   `full-readback`, or `device-profile` — see the
   [readback-sync-bandwidth-illusion](./01-readback-sync-bandwidth-illusion.yaml)
   lesson for why this matters). A number with no sync method stated is not
   a result you may quote anywhere in this repository's docs.
4. Validate: `pip install pyyaml jsonschema && python3 docs/nki-lessons/validate.py`.
5. Add a short pointer to the new file from the matching section of
   `../nki-optimization-lessons.md` (the prose document is still the
   primary read for a human; this directory is the machine-checkable
   backing record).

## Adding a general-purpose know-how item

Only add an item to `general-purpose-knowhow.yaml` if it (a) applies beyond
this repository's own examples, (b) is backed by an existing lesson's
`evidence`, and (c) is not already covered, even partly, by Neuron Agentic
Development's own skills (`neuron-nki-writing`, `neuron-nki-debugging`,
`neuron-nki-profiling`, `neuron-nki-profile-querying`,
`neuron-explorer-profile-schema`, and related agents) — link to NAD instead
of duplicating it. Keep the list short; a long list defeats its own purpose.
