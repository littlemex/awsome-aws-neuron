# VibeSys on Trainium2: an agent writes and tunes an NKI megakernel

[VibeSys](https://github.com/uw-syfi/vibesys) is a Claude Code plugin that runs a measurement-driven
optimization loop: a lead agent plans, subagents implement and judge candidates, and `vibesys-cli` runs
the check and benchmark jobs. This example runs its Trainium2 task `dense-qwen3-0.6b-trn2` (one
Qwen3-0.6B decode step as a single NKI kernel on the four NeuronCores of a `trn2.3xlarge`; random
weights, nothing to download) headless in an unprivileged Kubernetes Job, then re-measures the result in
a container the agent never ran in. See also the
[VibeSys blog post](https://syfi.cs.washington.edu/blog/2026-11-04-vibesys-trainium/).

## Prerequisites

- An EKS cluster with a `trn2.3xlarge` node and the Neuron device plugin
  ([architectures/amazon-eks](../../../architectures/amazon-eks)), and `kubectl`, `git` and `python3` where you
  run the commands.
- Access to a Claude model through an Anthropic-compatible endpoint, and a budget for it. The run in
  `results/2026-12-29` took 74 minutes of agent time and cost about 71 USD at list price.
- An image registry the nodes can pull from.

## Run it

```sh
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/use-cases/vibesys-trn2
./build.sh <registry>/vibesys-trn2          # prints the image by digest
kubectl create secret generic vibesys-model \
  --from-literal=ANTHROPIC_BASE_URL=https://<endpoint> --from-literal=ANTHROPIC_AUTH_TOKEN=<token>
IMAGE=<registry>/vibesys-trn2@sha256:<digest> ./run.sh
```

`run.sh` writes `~/awsome-aws-neuron-results/vibesys-trn2-result.json`, the full log, and `vibesys-trn2.bundle`
with the run's commits (`git clone vibesys-trn2.bundle`). It passes when the run promoted a kernel that passes the
accuracy check and is faster than the first correct one. Its header lists the variables it reads. Then
`kubectl delete secret vibesys-model`, and scale the Trainium node group back down.

## Files

| File | What it does |
| --- | --- |
| `run.sh` | Runs the Job and writes the result file through [`examples/common`](../../common/README.md) |
| `kubernetes/vibesys-job.yaml` | The optimizer (init container), the verifier (a second container), and a NetworkPolicy that keeps instance metadata away |
| `kubernetes/vibesys-worker-pod.yaml` | A Pod to run the steps by hand, for example the merlin task below |
| `build.sh`, `Dockerfile`, `setup.sh` | The image: Neuron SDK base, pinned Claude Code, `vibesys-cli` built from source, the vibesys sources |
| `run-vibesys.sh` | Runs `/vibesys:optimize` headless, checkpoints to `$OUT`, writes the result bundle |
| `verify.py`, `result.py` | Re-measure the best kernel against the first correct one; turn that into the example's checks |

## The image, the model and checkpoints

- `setup.sh` pins Claude Code 2.1.348. The image says which model that client is run with: the `Dockerfile`'s
  `CLAUDE_MODEL` argument (default `claude-opus-5-6`), also the label `com.anthropic.claude-code.models`.
  `run-vibesys.sh` uses it unless `MODEL` is set. Newer models refuse older clients
  (`Claude Code ... does not support this model; version ... or newer is required`).
- While the agent works, its commits are bundled into `$OUT/checkpoint.bundle` every 5 minutes, and a new run that
  finds that file resumes from it. The Job's `$OUT` is an `emptyDir`, which goes with the node: on Spot, replace the
  `out` volume with a PersistentVolumeClaim.

## Results

`dense-qwen3-0.6b-trn2`, `--megakernel-divide-and-conquer --budget time 90m --fanout 3` (2026-12-29 with a 60m
budget). `kernel_latency_ms`, median of 5 (min to max), measured by `verify.py` with no agent running,
alternating between the two kernels. Both pass the accuracy check.

| Run | First correct kernel | Best kernel | Model |
| --- | --- | --- | --- |
| 2026-12-29, promoted by VibeSys | 2.361 (2.289 to 2.406) | **1.830** (1.746 to 1.864) | `claude-opus-5-6` |
| 2026-12-28, named by hand | 7.552 (7.500 to 7.578) | 3.832 (3.790 to 3.860) | `claude-opus-5-5` |

The two rows are separate runs from the same stub; their "first correct kernel" differs because each agent wrote
its own. Files: [`results/2026-12-29/`](results/2026-12-29/) (the verifier's JSON and the run's commit list),
[`results/2026-12-28/`](results/2026-12-28/). The kernels themselves are not in this repository
(see [docs/model-support-policy.md](../../../docs/model-support-policy.md)).

Read them with these limits:

- **`run.sh` and `kubernetes/vibesys-job.yaml` have not been run on hardware.** The 2026-12-29 numbers came from the
  same image and `run-vibesys.sh` and `verify.py`, started as two Kubernetes Jobs (optimizer, then verifier in a fresh
  Pod) by another scheduler. There is therefore no result file of this example's `run.sh` yet.
- On 2026-12-28 VibeSys promoted nothing (the driver problem the patch below fixes), so the two commits were named by
  hand from the agent's [final report](results/2026-12-28/final-report.md). That run used Claude Code 2.1.304.
- Neither is a tuned result: both runs ended on their time budget.
- The candidate is Python that the evaluator imports, so it could patch the evaluator in its own process. Read the
  diff before claiming a speedup.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Driver | Claude Code | vibesys | Result | Verified in |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-29 | 2.34.0 | trn2.3xlarge, 1 node, Spot | Amazon EKS 1.36 | 2.32.6.0 | 2.1.348 | `4be2b9c` (CLI built from source) | 2.361 ms to 1.830 ms | `results/2026-12-29/` (not through `run.sh`) |
| 2026-12-28 | 2.34.0 | trn2.3xlarge, 1 node, Spot | Amazon EKS 1.36 | 2.32.6.0 | 2.1.304 | `4be2b9c` (CLI built from source) | 7.552 ms to 3.832 ms | #57 |

## The patches to vibesys-cli

The image builds `vibesys-cli` from the pinned vibesys commit `4be2b9c` (MIT license, kept):

- The released `vibesys-cli` 0.3.0 has no Neuron placements (`unknown key "placements.trn.resources.neuron"`):
  [uw-syfi/vibesys#4381](https://github.com/uw-syfi/vibesys/issues/4381).
- `patches/0001-neuron-idle-baseline.patch`: driver 2.32.6.0 reports 4096 bytes held on every physical core of an idle
  device, so the CLI refused every benchmark. The patch treats what each core holds when the daemon starts, up to one
  such page, as idle. It changes no model, operator or kernel.
  Upstream: [uw-syfi/vibesys#4382](https://github.com/uw-syfi/vibesys/issues/4382); here:
  [#58](https://github.com/littlemex/awsome-aws-neuron/issues/58). Delete it and move the pin once upstream handles it.

## Second use case: merlin's Ergo prefill kernel

`tasks/merlin-ergo-moe-prefill/` with `Dockerfile.merlin` turns
[uw-syfi/merlin#151](https://github.com/uw-syfi/merlin/issues/151) into a VibeSys task on one NeuronCore. It builds
from public sources only (uw-syfi/merlin, the head of its pull request #223, pinned by commit):

```sh
docker buildx build -f examples/use-cases/vibesys-trn2/Dockerfile.merlin -t <registry>/vibesys-merlin --push .
# then, in kubernetes/vibesys-worker-pod.yaml with that image:
SOURCE=/opt/merlin-base TASK=ergo-moe-prefill-1chip MODE_FLAGS= BUDGET=120m run-vibesys.sh
```

The check compares the kernel's output planes bit for bit with the pristine ones, the metric is candidate time over
pristine time, and `verify_merlin.py` re-measures twelve configurations in a new Pod. Measured on 2026-12-28 and 29 on
one `trn2.3xlarge` (Neuron SDK 2.33 image), kernel `moe_ep_prefill`, 4 local experts, median wall time, 5 alternating
rounds, output planes bit-equal in every configuration. The kernels belong to merlin; the changed commits are not
published.

**One-line change** (the pipelined loop's `d_s` `tensor_copy` on GpSimd instead of VectorE), against merlin `bd691040`:

| Configuration | base (us) | change (us) | |
| --- | --- | --- | --- |
| e4m1-4096-real | 2315.2 | 2265.3 | -2.16% |
| e4m1-4096-hot | 3407.2 | 3336.1 | -2.09% |
| e4m1-1024-real | 1343.5 | 1312.9 | -2.28% |
| uniform, `nopipe` and `fp8` configurations | | | within run-to-run spread |

**Merging the two programs' partial items, built inside the table builder** (`prefill_tables_kernel(balance=True)`),
against the one-line change. The kernel gets faster, but planning the merge costs time on the served path, so it is
**not worth enabling as is**:

| Configuration (e4m1, pipelined) | kernel | table build + kernel, first version | with a conditional 2-step plan |
| --- | --- | --- | --- |
| 1024 real | about -20% | -8.7% | -5.6% |
| 4096 real | -11% | -2.5% | +3.6% |
| 4096 hot | -8% | -2.0% | +2.0% |
| 4096 uniform (nothing to merge) | 0% | +15.9% | +9.5% |

## Things that stop a run

- **`unable to allocate shared memory(shm)`**: the harness hands the inputs to four ranks through `/dev/shm`; a
  container has 64 MB by default. The manifests mount 4 GiB.
- **The run exits 0 with subagents still working**: `claude -p` stops them 10 minutes after the lead's last turn unless
  `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0` (the script sets it).
- **The model bill is many times what you expect**: check that prompt caching works through your gateway. Ours cached
  nothing for requests with Claude Code's mid-conversation system messages; the script sets
  `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`.
- **A headless agent exits 0 having done nothing**: the result branch starts at the base commit, so
  `run-vibesys.sh` ends with exit 1 when there is no branch and 3 when it did not move.
- **A run ends early after a progress report**: headless Claude Code (seen with 2.1.348) exits when the lead has no background
  command of its own, and stops those of its workers. `run-vibesys.sh` resumes the session until the final report, or until
  15 minutes before the end of the budget; `turns.txt` in `$OUT` lists the turns.

The agent runs with `--dangerously-skip-permissions`. Give the Pod nothing you would not give the model: no service
account token, no cloud credential, and block instance metadata.
