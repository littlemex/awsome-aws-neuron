# Agent Instructions for awsome-aws-neuron

> These instructions apply to **all** AI-assisted contributions to
> `littlemex/awsome-aws-neuron`. They complement
> [CONTRIBUTING.md](./CONTRIBUTING.md), which remains the authority on
> contribution format and process.

## 1. Contribution Policy

### Duplicate-work checks

This repository only holds AWS Neuron (Trainium / Inferentia) specific
material. Most generic infrastructure (a plain EKS cluster template, a
Prometheus/Grafana stack, a generic Slurm healthcheck) already has a home in
[awslabs/awsome-distributed-ai](https://github.com/awslabs/awsome-distributed-ai).
Before proposing a PR, run these checks against **both** repositories:

```bash
gh issue view <issue_number> --repo littlemex/awsome-aws-neuron --comments
gh pr list --repo littlemex/awsome-aws-neuron --state open --search "<issue_number> in:body"
gh pr list --repo littlemex/awsome-aws-neuron --state open --search "<short area keywords>"

gh issue view <issue_number> --repo awslabs/awsome-distributed-ai --comments
gh pr list --repo awslabs/awsome-distributed-ai --state open --search "<short area keywords>"
```

- If an open PR in either repository already addresses the same fix, do not
  open another.
- If the thing you want to add is generic enough that it would work
  unchanged for an NVIDIA GPU cluster (a VPC template, a monitoring stack, a
  healthcheck script with no Neuron-specific logic), it belongs upstream in
  `awslabs/awsome-distributed-ai`, not here. Link to it from this repo's
  README instead of duplicating it.
- Only the Neuron-specific delta — what changes because the accelerator is
  Trainium/Inferentia rather than a GPU — lives in this repository.
- If your approach is materially different from an existing PR, explain the
  difference in the issue.

### No low-value busywork PRs

Judge a change by its impact, not its diff size. An atomic fix is welcome
when it corrects a concrete functional, correctness, or user-facing defect
(a broken command, a wrong path, a bug in a script) with proportionate
verification. Do not open PRs for edits with no concrete impact (pure style
preference, cosmetic rewording), do not bundle unrelated cleanup, and do
not pad a focused fix to make it look substantive.

### Accountability

- A human submitter must understand and defend the change end-to-end, review
  every changed line, and run the relevant verification.
- This repository ships **runnable reference material, not a library**: the
  test for a change is that the example actually works on the target
  hardware. "Real-hardware evidence" means an end-to-end run on actual
  Trainium or Inferentia instances at the stated scale — not a CPU-only
  dry run, not a mock, not a compile-only check.
- Every example README must carry a **Verified environment** table, one row
  per verified configuration, with these columns:

  | Date | Neuron SDK | Instance | Orchestrator | Verified in |
  | --- | --- | --- | --- | --- |
  | 2026-01-15 | 2.27.0 | trn2.48xlarge, 2 nodes | Amazon EKS 1.33 | #42 |

  *Instance* is the type and count actually run. *Orchestrator* includes its
  version (`Amazon EKS 1.36`), or `EC2` if there is none. *Verified in* is the
  pull request in this repository whose `## Test Results` holds the evidence.
  Add columns before *Verified in* for anything that affects reproduction and
  is not pinned in the example's own files (AMI release, driver, Helm chart,
  container images, capacity type, an upstream commit), and optionally a
  *Result* column with the numbers the run printed.
- **Stale rule**: a verified-environment row whose Neuron SDK version is
  more than two Neuron SDK releases behind the current release is marked
  `stale` in the table and should be re-verified before being trusted.
- PR descriptions for AI-assisted work **must** include:
  - Why this is not duplicating an existing PR here or in
    `awslabs/awsome-distributed-ai`.
  - How the change was verified, proportionate to the change:
    - **New or functionally changed example**: an end-to-end run on
          the target Neuron hardware, recorded as described in
          [Reproducible test results](#reproducible-test-results), and an
          updated verified-environment table row. Running this e2e
          verification is the PR author's responsibility.
    - **Small functional fix**: verification proportionate to the
          change (a build, a targeted test, or a reviewable demonstration
          of the fix).
    - **No functional impact**: write `docs-only` under
          `## Test Results`.
  - Evidence logs pasted into an issue or PR **must** be redacted first:
    no 12-digit AWS account IDs, no `arn:aws:...` with an account ID, no
    EC2 Capacity Reservation IDs (`cr-...`), no IP addresses.

### Reproducible test results

Anyone must be able to repeat a pull request's verification by setting
environment variables and pasting one block, and the evidence must show that
the code of the pull request is what ran.

- **One entry point per example.** Every example has a `run.sh` that runs it
  end to end on the current `kubectl` context. Its header lists the
  environment variables it reads; nothing else is edited by hand. It ends by
  writing a result file, `<job>-result.json`, through
  [`examples/common/run_example.py`](./examples/common/run_example.py), and
  exits non-zero unless the run passed.
- **The result file is the evidence, not the log.** It is a few dozen lines:
  the git commit and whether the example's files were committed
  (`tree_clean`), the instance type, capacity type, image digests and
  Kubernetes version, the example's own checks (for a training example:
  the device is a Neuron device, every step ran, the gradient is finite and
  non-zero, the weights moved), whether the scripts the pod ran have the
  SHA-256 of the files in the checkout, and `passed`. The full log is
  written beside it and is not pasted.
- **`## Test Plan` is one copy-paste block.** Environment-specific values
  appear only as `export` lines at the top; then `git clone`, `git checkout`
  of the tested commit, every `run.sh`, and cleanup. Steps the reader must
  do once (building an image, creating the cluster) are part of the block or
  linked to the README section that has them.
- **`## Test Results` holds the result files verbatim**, one `json` block
  per example. A change to anything but Markdown in the example directory
  or in `examples/common` after the tested commit invalidates its result;
  run it again and replace the block.
- **The result file is self-reported.** Paste it as `run.sh` wrote it; do
  not write or edit one by hand, and do not paste the result of another
  commit. Paste the result file, not the terminal output: an `export` line
  can hold an account ID, and the default EKS context name is an ARN. If an
  example cannot be run, leave Test Results empty and ask a maintainer for
  the `test-results-exempt` label, with the reason.
- The workflow `.github/workflows/pr-test-results.yml`, taken from the base
  branch, checks what git can confirm on every pull request and when its
  description or labels change: the Test Plan checks out the tested commit
  and runs every changed example's `run.sh`, every result file passed at
  that commit, and nothing but Markdown changed since. The ways a result can
  still pass by mistake are tracked in #29.

### Model-support rule

This repository does not host model definitions or operator
implementations. See [docs/model-support-policy.md](./docs/model-support-policy.md)
for the full boundary; in short: a model port belongs upstream (e.g. in
vLLM or a Neuron plugin), and this repo only pins a commit or image digest
and links to the upstream PR. Do not hide a model port in a `sed`
substitution or a local patch — if it changes model or operator behavior, it
is a port, and it does not belong here. Patches that only make an upstream
framework run on Neuron are allowed under "Integration patches" in the
policy.

### Fail-closed behavior

If the work is duplicate, trivial busywork, generic enough to belong
upstream, or a disguised model port, or if you cannot provide the
verification required above, **do not proceed**. Return a short
explanation of what is missing.

## 2. Repository Layout — where things go

| Directory | Contents |
| --- | --- |
| `architectures/` | Cluster-level reference architectures, one per orchestrator (Amazon EKS, SageMaker HyperPod EKS/Slurm, AWS PCS, AWS ParallelCluster), configured for Trainium/Inferentia node groups |
| `examples/training/` | Framework-centric training examples (NxD Training, PyTorch/XLA, JAX, …) |
| `examples/use-cases/` | Model- or application-specific examples built on top of the training/inference examples |
| `examples/inference/` | Serving examples, organized by engine (vLLM Neuron plugin, NxD Inference, …) |
| `examples/common/` | Shared tools that every example's `run.sh` uses to run the example and write its result file |
| `micro-benchmarks/` | Low-level performance benchmarks (collectives, kernel-level measurements) on Trainium/Inferentia |
| `validation/` | Environment and cluster health validation for Neuron nodes |
| `observability/` | Monitoring stacks and metrics exporters for Neuron device metrics |
| `docs/` | Cross-cutting prose documentation (see [docs/README.md](./docs/README.md)) |
| `skills/` | Agent skills (Claude Code skill format) that serve this repository's own docs and examples to an agent, e.g. a pitfall checklist for a cross-cutting doc under `docs/` |

Placement rules for new content:

- **Extend before create** (applies repo-wide — examples,
  micro-benchmarks, and architectures alike). Before adding a new
  directory, check whether an existing one already covers the same
  framework, engine, or benchmark. Prefer updating it — a new variant
  subdirectory, model recipe, or README section — over adding a parallel
  sibling. A new directory is justified only when its dependencies or
  execution model differ materially from the closest existing one; name
  that closest sibling in the PR and explain why extending it is not
  enough. Existing sibling directories are not presumed duplicates — do
  not consolidate them retroactively under this rule. Unbounded
  near-duplicate directories are a maintenance liability.
- A **training framework** example goes to `examples/training/<framework>/`.
- A **specific model or application** (even if it trains) goes to
  `examples/use-cases/<name>/`.
- Anything whose purpose is **serving** goes to
  `examples/inference/<engine>/<name>/`.
- Kernel- or collective-level performance measurement goes to
  `micro-benchmarks/`.
- Every example is **self-contained**: its own README (prerequisites,
  copy-pasteable run instructions, known issues, verified-environment
  table), pinned dependency versions (no `latest` tags, image digests over
  tags where available), and everything needed to run it apart from the
  shared runner in `examples/common/`. See
  "Contributions format" in CONTRIBUTING.md.

## 3. Development Workflow

There is no repo-wide build or test suite, and **no CI job can verify an
example end-to-end on real hardware**. The only verification that counts is
running the example on its target Trainium/Inferentia hardware, following
its own README, end to end.

Supporting checks — useful, but never sufficient on their own:

- Markdown follows the root [`.markdownlint.jsonc`](./.markdownlint.jsonc)
  (`npx markdownlint-cli2 "<changed files>"`), run automatically in CI on
  changed files.
- CloudFormation changes under `architectures/` are linted with `cfn-lint`
  in CI on changed files; Terraform changes should additionally be checked
  with `terraform validate` locally.
- A change to a shared file (a shared Dockerfile base layer, a script
  reused by multiple examples, an architecture building block) affects
  every consumer — enumerate the affected assets and verify each one that
  the change can break.

## 4. Domain-Specific Guides

None yet. As sub-trees (e.g. a SageMaker HyperPod EKS Terraform module, or
a Slinky Slurm setup) grow their own conventions, add a scoped `AGENTS.md`
next to them and link it here.
