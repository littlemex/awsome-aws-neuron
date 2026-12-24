# Shared tools for running the examples

Every example's `run.sh` calls [`run_example.py`](./run_example.py), so every run leaves the same kind of evidence: a short result file that shows which commit ran, on what, and whether the example's own checks passed. This is the file a pull request pastes under `## Test Results` (see "Accountability" in [AGENTS.md](../../AGENTS.md)).

| File | Runs on | Purpose |
|---|---|---|
| `run_example.py` | the machine with `kubectl` | Creates the example's ConfigMap, applies its manifest, waits for the Job that carries the evidence, and writes `<job>-result.json` and the logs of every pod |
| `result_line.py` | inside the example's pod | Adds the SHA-256 of the scripts the pod was given and the versions of the key packages to the example's own result, and prints it as one `[RESULT]` line. If the result has a top-level `detail` key, it is printed separately as one `[DETAIL]` line instead of being part of `[RESULT]` |

## Use

The machine that runs `run.sh` needs Python 3 (standard library only), `git` and `kubectl`. The Job runs in `NAMESPACE`, or in the namespace of the `kubectl` context when it is not set.

```bash
export KUBE_CONTEXT=$(kubectl config current-context)
export RESULT_DIR=$HOME/awsome-aws-neuron-results
examples/training/grpo-pytorch/run.sh
```

`run.sh` exits 0 only when the run passed. It refuses to start when the example or this directory has uncommitted changes, so that the result names the code that ran; `ALLOW_DIRTY=1` runs anyway and records `tree_clean: false`. It also refuses when a Job of the manifest is still running. `RESULT_DIR` defaults to `~/awsome-aws-neuron-results`. Optional environment variables: `NAMESPACE`, and `KEEP=1` to keep the manifest's objects and the ConfigMap afterwards; otherwise every object of the manifest is deleted at the start and at the end, also when the run is interrupted (Ctrl-C, SIGTERM or SIGHUP). Deletion at the start waits until the pods of an earlier run are gone. When a log cannot be read after three tries, the objects are kept so that the log can be read again with `kubectl logs`, and the result lists the container under `log_not_read`. A refused run removes the result file of an earlier run first. The wait ends early when another Job of the manifest fails.

## The result file

| Field | Meaning |
|---|---|
| `example`, `commit`, `tree_clean` | The example directory, the checked-out commit, and whether the example's files and this directory had no uncommitted change |
| `started`, `finished`, `job_succeeded`, `jobs` | When the Job ran, in UTC, whether it reached the `Complete` condition, and the final condition of every Job of the manifest (`running` when it had none) |
| `node`, `images`, `kubernetes` | Instance type and capacity type of the evidence pod's node (left out when the user cannot read nodes; a result pasted into a pull request needs `node.instance_type`), the image digests of every pod of the manifest (a private ECR registry is shown as `<private-ecr>`, and any other 12-digit number as `<account>`), and the Kubernetes server version |
| `packages` | Versions of the packages that decide whether the run reproduces, as installed in the pod |
| example-specific fields | For a training example: the device and the metrics of every step |
| `checks` | The example's own checks (at least one), plus `scripts_match_checkout`: the SHA-256 that the pod computed for every script it was given equals the SHA-256 of that file in the checkout, which is listed in `scripts_sha256` |
| `passed` | `job_succeeded`, no Job of the manifest `Failed`, exactly one `[RESULT]` line was found, and every check is the JSON value `true`. The pod's fields add to the result and cannot replace the ones measured on the host |

The result file holds no node name, IP address or account ID. The full log, with every container of every pod of the manifest, is written beside it as `<job>-<UTC time>.log`, named in `log_file`, and is not meant to be pasted. If the example ships a `[DETAIL]` line, its JSON is written beside the log too, as `<job>-<UTC time>-detail.json`, named in `detail_file`; this is also not meant to be pasted -- it is where step-by-step or dispatch-level records that would make the result itself too large to paste belong (see `result_line.py` above).

## Add an example

1. Make the Job write its result as JSON with a `checks` object of booleans, then run `python3 /opt/<dir>/result_line.py <result file> /opt/<dir>` as its last step. Keep the result itself a few dozen lines (AGENTS.md's "Accountability"); if an example naturally produces step-by-step or dispatch-level records, nest them under a top-level `detail` key instead of a top-level field -- `result_line.py` moves `detail` to its own `[DETAIL]` line automatically.
2. Add a `run.sh` that calls `run_example.py` with the manifest, the ConfigMap name and every file the pods mount. When the manifest has more than one Job, name the one whose pod prints the `[RESULT]` line with `--job`.
