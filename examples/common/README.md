# Shared tools for running the examples

Every example's `run.sh` calls [`run_example.py`](./run_example.py), so every run leaves the same kind of evidence: a short result file that shows which commit ran, on what, and whether the example's own checks passed. This is the file a pull request pastes under `## Test Results` (see "Accountability" in [AGENTS.md](../../AGENTS.md)).

| File | Runs on | Purpose |
|---|---|---|
| `run_example.py` | the machine with `kubectl` | Creates the example's ConfigMap, starts its Job, waits, and writes `<job>-result.json` and the full pod log |
| `result_line.py` | inside the example's pod | Adds the SHA-256 of the scripts the pod was given and the versions of the key packages to the example's own result, and prints it as one `[RESULT]` line |

## Use

The machine that runs `run.sh` needs Python 3 (standard library only), `git` and `kubectl`. The Job runs in `NAMESPACE`, or in the namespace of the `kubectl` context when it is not set.

```bash
export KUBE_CONTEXT=$(kubectl config current-context)
export RESULT_DIR=$PWD/results
examples/training/grpo-pytorch/run.sh
```

`run.sh` exits 0 only when the run passed. Optional environment variables: `NAMESPACE`, and `KEEP=1` to keep the Job and the ConfigMap afterwards.

## The result file

| Field | Meaning |
|---|---|
| `example`, `commit`, `tree_clean` | The example directory, the checked-out commit, and whether the example's files and this directory had no uncommitted change |
| `started`, `finished`, `job_succeeded` | When the Job ran and whether Kubernetes counted it as succeeded |
| `node`, `images`, `kubernetes` | Instance type and capacity type of the node, the image digests the pod ran (a private ECR registry is shown as `<private-ecr>`), and the Kubernetes server version |
| `packages` | Versions of the packages that decide whether the run reproduces, as installed in the pod |
| example-specific fields | For a training example: the device and the metrics of every step |
| `checks` | The example's own checks, plus `scripts_match_checkout`: the SHA-256 that the pod computed for every script it was given equals the SHA-256 of that file in the checkout, which is listed in `scripts_sha256` |
| `passed` | `job_succeeded`, a `[RESULT]` line was found, and every check is true |

The result file holds no node name, IP address or account ID. The full log is written beside it as `<job>-<time>.log` and is not meant to be pasted.

## Add an example

1. Make the Job write its result as JSON with a `checks` object of booleans, then run `python3 /opt/<dir>/result_line.py <result file> /opt/<dir>` as its last step.
2. Add a `run.sh` that calls `run_example.py` with the Job manifest, the ConfigMap name and every file the Job mounts.
