## Purpose

<!-- Link related issues using "Fixes #123" or "Relates to #123" -->

## Changes

<!-- Summarize the changes made in this PR -->

-

## Test Plan

**Environment:**

- AWS Service:
- Instance type:
- Number of nodes:

What to check:

**Test commands:**

<!--
One block that anyone can paste after changing only the export lines:
clone, check out the tested commit, run every run.sh, clean up.
See "Reproducible test results" in AGENTS.md.
-->

```bash
export KUBE_CONTEXT=$(kubectl config current-context)
export RESULT_DIR=$HOME/awsome-aws-neuron-results
export PR_NUMBER=
export TESTED_COMMIT=
bash -euo pipefail <<'EOF_TEST'
rm -rf awsome-aws-neuron-test
git clone https://github.com/littlemex/awsome-aws-neuron.git awsome-aws-neuron-test
cd awsome-aws-neuron-test
git fetch origin "pull/$PR_NUMBER/head"
git checkout "$TESTED_COMMIT"
cd ..
rm -rf awsome-aws-neuron-test
EOF_TEST
```

## Test Results

<!--
REQUIRED for functional changes: paste the result file that each run.sh
wrote (<job>-result.json), verbatim, one json block per example. Do not
paste the full log.

For changes with no functional impact, replace this section's content with
the single word: docs-only
-->

```json
```

## Directory Structure

<!-- If adding or updating an example, ensure it follows the expected layout below. -->

```text
examples/
└── <category>/                 # training, use-cases, or inference
    └── <name>/                 # e.g. nxd-training, trn-llm-finetune, vllm/<sample>
        ├── Dockerfile          # Container / environment setup
        ├── README.md           # Overview, prerequisites, usage
        ├── slurm/              # Slurm-specific launch scripts
        ├── kubernetes/         # Kubernetes manifests
        └── hyperpod-eks/       # HyperPod EKS instructions
```

- `training/` for framework-centric training examples, `use-cases/` for
  model- or application-specific examples, `inference/` for serving
  examples organized by engine (see [AGENTS.md](https://github.com/littlemex/awsome-aws-neuron/blob/main/AGENTS.md) for placement rules).

- Top-level files (`Dockerfile`, `README.md`, training scripts, configs) cover general setup.
- Subdirectories (`slurm/`, `kubernetes/`, `hyperpod-eks/`) contain service-specific launch instructions.
- Not all service subdirectories are required — include only the ones relevant to your test case.

## Checklist

- [ ] I have read the [contributing guidelines](https://github.com/littlemex/awsome-aws-neuron/blob/main/CONTRIBUTING.md).
- [ ] I am working against the latest `main` branch.
- [ ] I have searched existing open and recently merged PRs to confirm this is not a duplicate.
- [ ] I have checked that this is not already covered generically in [awslabs/awsome-distributed-ai](https://github.com/awslabs/awsome-distributed-ai).
- [ ] The contribution is self-contained with documentation and scripts.
- [ ] External dependencies are pinned to a specific version, commit, or image digest (no `latest`).
- [ ] A README is included or updated with prerequisites, instructions, known issues, and a verified-environment table.
- [ ] New test cases follow the [expected directory structure](#directory-structure).
- [ ] The Status table in the root README is updated if this PR adds the first content under a top-level directory.
- [ ] This PR does not add a model definition or operator implementation (see [docs/model-support-policy.md](https://github.com/littlemex/awsome-aws-neuron/blob/main/docs/model-support-policy.md)).
- [ ] Test Results above contain the result file of every changed example, from the commit in the Test Plan, with `"passed": true` (or this PR is marked `docs-only`).
