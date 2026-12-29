# VibeSys on Trainium2: an agent writes and tunes an NKI megakernel

[VibeSys](https://github.com/uw-syfi/vibesys) is a Claude Code plugin that runs a measurement-driven
optimization loop: a lead agent plans, subagents implement and judge candidates, and `vibesys-cli` runs
the check and benchmark jobs. This example runs its Trainium2 task `dense-qwen3-0.6b-trn2` (one
Qwen3-0.6B decode step as a single NKI kernel on the four NeuronCores of a `trn2.3xlarge`; random
weights, nothing to download) headless in an unprivileged Kubernetes Pod, then re-measures the result
in a second Pod the agent never touched. See also the [VibeSys blog
post](https://syfi.cs.washington.edu/blog/2026-11-04-vibesys-trainium/).

## Prerequisites

- An EKS cluster with a `trn2.3xlarge` node and the Neuron device plugin
  ([architectures/amazon-eks](../../../architectures/amazon-eks)).
- Access to a Claude model through an Anthropic-compatible endpoint, and a budget for it. A run of
  about 90 minutes makes several hundred model calls.
- An image registry the nodes can pull from.

## Files

| File | What it does |
| --- | --- |
| `build.sh` | 0. Builds the image with `docker buildx` and prints it by digest |
| `Dockerfile`, `setup.sh` | The image: Neuron SDK base, pinned Claude Code, `vibesys-cli` built from source, the vibesys sources |
| `worker.yaml` | 1. The Pod (4 GiB of `/dev/shm`, no service account token) and a NetworkPolicy that keeps instance metadata away |
| `run-vibesys.sh` | 2. Inside the worker Pod: runs `/vibesys:optimize` headless and writes `$OUT` (result branch as a git bundle, log) |
| `verify.py` | 3. Inside a fresh Pod: re-measures the bundle's best kernel against its first correct one |

## Run it

```sh
./build.sh <registry>/vibesys-trn2                     # put the printed digest into worker.yaml
kubectl apply -f worker.yaml
kubectl exec -it vibesys-worker -- bash
  export ANTHROPIC_BASE_URL=... ANTHROPIC_AUTH_TOKEN=...   # in the Pod; never bake it into the image
  BUDGET=90m /opt/vibesys-trn2/run-vibesys.sh
kubectl cp vibesys-worker:/home/vibesys/out ./out
kubectl delete pod vibesys-worker
```

Then start a second Pod from `worker.yaml` under another name, copy `out/result.bundle` into it and run:

```sh
python3 /opt/vibesys-trn2/verify.py --bundle result.bundle \
  --tasks /opt/vibesys-trn2/vibesys/examples/kernels/megakernels --out verify.json
  # add --baseline COMMIT --best COMMIT to measure commits the run did not promote
```

Scale the Trainium node group back down when you are done.

## Results of one run

`dense-qwen3-0.6b-trn2`, `--megakernel-divide-and-conquer --budget time 90m --fanout 3`, model
`claude-opus-5-5`, on 2026-12-28. The task starts from a stub.

| Kernel | `kernel_latency_ms`, median of 5 (min to max) |
| --- | --- |
| First kernel that passes the check (`8a7afb6`) | 7.552 (7.500 to 7.578) |
| Best candidate (`80b710f`) | **3.832** (3.790 to 3.860) |

Both were measured by `verify.py` in a new Pod on the same node, with no agent running, alternating
between the two. Both pass the check (three seeded trials, one NKI kernel call per rank). The numbers,
the check's details and the hashes of the candidate files are in
[`results/2026-12-28/`](results/2026-12-28/). The candidate kernel itself is not in this repository
(see [docs/model-support-policy.md](../../../docs/model-support-policy.md)).

Read them with these limits:

- **VibeSys itself promoted nothing.** `vibesys-cli` refused every benchmark job because the idle
  device reports 4096 bytes held on each physical core, so the result branch never moved and no
  `compare` verdict exists. The two commits above were named by hand from the agent's final report
  ([`final-report.md`](results/2026-12-28/final-report.md)); the report's own timings are single
  unofficial readings.
- **Not a tuned result.** The report puts the floor near 0.41 ms, and the run ended on its time budget.
- The candidate's `submission.py` was read and `kernel.py` searched for access to the evaluator; none
  was found. That is not a full review.

The run took 77 minutes and its model calls cost about 36 USD at list price. Earlier attempts that
stopped on the problems below cost about 50 USD more, 45 of it in one 17-minute run without prompt
caching.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Verified in | Claude Code | vibesys | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-28 | 2.34.0 | trn2.3xlarge, 1 node, Spot | Amazon EKS 1.36 | #57 | 2.1.304 | `4be2b9c` (CLI built from source) | 7.552 ms to 3.832 ms |

The optimizer run installed the tools at Pod start with `setup.sh`; the verifier ran the image built from
the `Dockerfile`, with the current `verify.py` copied in (the one baked into that image predates
`--baseline` and `--best`). Neuron driver 2.32.6.0, kernel 6.18.65-130.183.amzn2023.

## Images

`setup.sh` pins Claude Code 2.1.348. Claude Opus 5.6 refuses clients older than 2.1.323 (`Claude Code 2.1.304 does not
support this model`), so the images built before 2026-12-29 run only older models. The verified run above used 2.1.304.
The builds of the current files, as pushed to our private registry (yours will have another digest: the build is not
reproducible bit for bit):

| Built from | Claude Code | Digest |
| --- | --- | --- |
| `Dockerfile` | 2.1.348 | `sha256:530f141cae8a0132ecf57caadf4c206c400178ac9d0a0054d0f86c77367be129` |
| `Dockerfile.merlin` | 2.1.348 | `sha256:571a16e3e08aa1c76b8539cfb1095c075cfac6e4d262dac0f87151e1680ccbcc` |

Built 2026-12-29 with AWS CodeBuild from commit `a991dd0`; the build itself runs `claude --version` and
`vibesys-cli --version`. **No optimizer run has used these two images yet**: treat them as built, not verified.

## The patch to vibesys-cli

`patches/0001-neuron-idle-baseline.patch`, applied by `setup.sh` to the pinned vibesys commit
`4be2b9c` (MIT license, kept). It changes one file of the CLI's Neuron busy check
(`cli/internal/resource/neuron/devices.go`, plus a test): what each physical core holds when the daemon
starts, up to one 4096-byte page, is treated as idle. Without it, driver 2.32.6.0 makes the CLI refuse
every benchmark. It changes no model, operator or kernel. Tracked in
[#58](https://github.com/littlemex/awsome-aws-neuron/issues/58); delete it and move the pin once
upstream handles this. **The results below were measured before this patch existed.**

## A second task: merlin's Ergo prefill kernel

`tasks/merlin-ergo-moe-prefill/` with `Dockerfile.merlin` turns
[uw-syfi/merlin#151](https://github.com/uw-syfi/merlin/issues/151) into a VibeSys task on one
NeuronCore: the check compares the kernel's output planes bit for bit with the pristine ones, the metric is
candidate time over pristine time, and `verify_merlin.py` re-measures twelve configurations in a new Pod.
Run it with `SOURCE=/opt/merlin-base TASK=ergo-moe-prefill-1chip MODE_FLAGS= run-vibesys.sh`. The kernel
it produced belongs to merlin and is not kept here.

## Things that stop a run

- **`unknown key "placements.trn.resources.neuron"`**: the released `vibesys-cli` 0.3.0 has no Neuron
  placements ([uw-syfi/vibesys#4381](https://github.com/uw-syfi/vibesys/issues/4381)). The image builds
  the CLI from a pinned commit.
- **`unable to allocate shared memory(shm)`**: the harness hands the inputs to four ranks through
  `/dev/shm`; a container has 64 MB by default. `worker.yaml` mounts 4 GiB.
- **The run exits 0 with subagents still working**: `claude -p` stops them 10 minutes after the lead's
  last turn unless `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0` (the script sets it).
- **The model bill is many times what you expect**: check that prompt caching works through your gateway.
  Ours cached nothing for requests with Claude Code's mid-conversation system messages; the script sets
  `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`.
- **`/dev/neuron0 is in use ... held by no process neuron-ls can see`**: see the limits above; benchmark
  jobs are refused on this driver with the CLI as built here.
- **`Claude Code ... does not support this model; version ... or newer is required`** (HTTP 400 on the first real call,
  while a plain `curl` to the same endpoint works): the client is too old for the model. Raise `CLAUDE_VERSION` and
  `CLAUDE_SHA512` in `setup.sh`.
- **A headless agent exits 0 having done nothing**: the script fails (exit 1) unless the result branch exists. The branch starts at the base commit, so a run that promoted nothing ends with exit 3 and the file `no-gain` instead of `done`.

## Limits

- This example has no `run.sh` that runs it end to end and writes a result file, as
  [AGENTS.md](../../../AGENTS.md#reproducible-test-results) asks: the steps above are run by hand, and the
  results below are `verify.py`'s output from one such run.
- The agent runs with `--dangerously-skip-permissions`. Give the Pod nothing you would not give the
  model: no service account token, no cloud credential, and block instance metadata.
- `verify.py` takes only the candidate's directory into a pristine task tree, but the candidate is still
  Python that the evaluator imports, so it could patch the evaluator in its own process. Read the diff
  before claiming a speedup.
