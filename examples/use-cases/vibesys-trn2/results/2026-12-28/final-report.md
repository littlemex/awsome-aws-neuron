Final report: the 90-minute budget is spent and the decode step is a working single kernel with a ~49% faster candidate, but there's no official number. The CLI refused every timed measurement, so nothing was promoted.

**Headline.** The task started as a stub. It now has a correct decode step that runs as one NKI kernel call per rank on 4 ranks, and the review passed it. The fastest candidate passes every correctness check and ran 3.837 ms in an unofficial benchmark, against 7.529 ms for the first working kernel. That's about 49% faster. Both numbers are single unofficial runs, not measurements, and no `compare` verdict exists. `vibesys-cli result` reports nothing promoted, so the first kernel is the result branch's starting commit.

**What stopped the official measurements.** The CLI refused every measurement before it ran (j7, j8, j18, j26, j31, j32): "/dev/neuron0 is in use: 8 of its 8 physical cores hold device memory (4096 bytes each) … held by no process neuron-ls can see". The driver's memory statistics show those 4096 bytes on every core whenever the device is idle, even with no process holding it. Correctness checks and other device jobs ran normally. Fixing this is yours to do, for example by resetting the Neuron driver or changing how the CLI decides the device is in use. I left the CLI and machine configuration alone.

**What changed**, each step's unofficial `kernel_latency_ms`:

| Step | Unofficial time | Job |
|---|---|---|
| First working kernel (plan 1) | 7.529 ms | j21 |
| + fused vector multiply-and-sum (plan 3) and the output projection split across the two physical cores (plan 4) | 6.194 ms | j27 |
| + on-chip vector broadcasts (plan 5) | 5.745 ms | j29 |
| + on-chip attention transposes and selectors (plan 5, step 2) | 5.333 ms | j36 |
| + on-chip q/k/v regrouping (plan 5, step 3) | 4.176 ms | j40 |
| + on-chip feed-forward regrouping (plan 5, step 4) | 3.925 ms | j44 |
| + one fewer copy after each all-reduce (plan 5, step 6) | **3.837 ms** | j47 |

The merged candidate after plan 5's first step came in at 5.745 ms, against the 5.75 ms I predicted from the parts. The candidate to measure is `80b710f`. Its code passed review, pending a "better" verdict from `compare`, and so did every commit in the merge chain.

**What we learned**
- **The time isn't in reading weights.** The best possible time is about 0.41 ms. Each small copy that waits on the one before it costs roughly 1.5–7 µs, and removing those copies is what paid. The kernel streams its weights well within the time it takes.
- **Where the time goes now.** The stage-timing tool (plan 2) is built and two runs of it agree. It profiled the merge at an intermediate commit (`7d5d123`, before plan 5's steps 3 and 4) at 4.83 ms. There, 37% was the chain from the norm through the q/k/v projections into the head norm and RoPE; part of it, the q/k/v round trip, was removed afterwards. The feed-forward block took 26%, and the two all-reduces per layer 19%, mostly waiting on the other ranks.
- **Limits found.** Splitting the whole layer loop between the two physical cores looks capped: halving the output projection saved only 5%. Prefetching the norm weights (plan 5, step 5) gave no gain. Running the all-reduce directly from on-chip memory (plan 5, step 7) passed the simulator but failed to compile on the device (j48).

**Decisions I made for you**
- **Leftover background service:** I stopped (SIGTERM) a `vibesysd` process left from a deleted earlier checkout. It blocked a new one and was running no jobs. I also ran `vibesys-cli daemon forget` on this repository's stale store record.
- **Simpler evidence:** with measurements refused, I accepted changes on a passing device check plus the check's or benchmark's own timing. I merged them into one candidate (plan 6) and reviewed each top commit.
- **Stage-by-stage division never started:** the starting point was never measured and the design kept changing, so I didn't write the first phase map or split the work by stage.
- **Left out:** the second step of the two-core split, the norm-weight prefetch, and a scattered weight-read version that ran 2.5× slower (j30).

**Where to pick up.** Once measurements run, measure the first kernel `8a7afb6` with `--no-plan` and the candidate with `vibesys-cli submit measure 80b710f07c37b345eea71ebeaea771870c4af6e7 --plan 5`. Then run `compare` between them and promote on "better"; its code review already passed. That commit is on branch `vibesys-work/dense-qwen3-0.6b-trn2/plan-5-on6`. The tip of that branch is the failed step 7 commit `8981710`, so measure `80b710f`, not the branch head. Plans 3–6 are parked with these notes, the workstreams are paused, every worktree is removed with the branches kept, and your checkout is clean on `main`.

**Self-check**
1. No promotions, because there was no measurement. Code reviews pending "better": `4c9d305`, `7d5d123`, `b79fb4f`, `61b99b8`, `80b710f`.
2. There's no headline from `vibesys-cli result` (it exits 1, nothing promoted). Every number above is labelled unofficial.
3. No plan is left `chosen`.
4. No slots are idle; the budget is spent and every agent has finished.
5. No gain cites a `compare` verdict, because none exists. All gains are unofficial command-job readings (j21, j27, j29, j36, j40, j44, j47).
