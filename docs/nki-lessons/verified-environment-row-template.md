# Verified-environment row template

Every example's README carries a **Verified environment** table, one row per
verified configuration -- this is the existing rule in
[AGENTS.md](../../AGENTS.md#no-low-value-busywork-prs); this file only gives a
copy-pasteable blank row in the same shape so it is filled consistently, and
so the NKI lesson records above can point at a row here instead of
re-describing the environment.

```markdown
| Date | Neuron SDK | Instance | Orchestrator | Verified in |
| --- | --- | --- | --- | --- |
| YYYY-MM-DD | x.y.z | trn2.__xlarge, N nodes | Amazon EKS x.y / EC2 | #NNN |
```

Rules (from AGENTS.md, repeated here for convenience):

- *Instance* is the type and count actually run.
- *Orchestrator* includes its version (e.g. `Amazon EKS 1.36`), or `EC2` if
  there is none.
- *Verified in* is the pull request whose `## Test Results` holds the
  evidence.
- Add columns before *Verified in* for anything that affects reproduction and
  is not pinned in the example's own files (AMI release, driver, Helm chart,
  container image, capacity type, an upstream commit), and optionally a
  *Result* column with the numbers the run printed.
- A row whose Neuron SDK version is more than two Neuron SDK releases behind
  current is `stale` and should be re-verified before being trusted.

For an NKI lesson record under `docs/nki-lessons/*.yaml`, use the finer-grained
`tested_on` / `versions` keys instead of this table (a lesson is usually
narrower than a full example's verified configuration) -- but when a lesson
and an example's verified-environment row describe the same run, link them by
putting the row's PR number (the *Verified in* column) into the lesson's
`evidence[].ref`.
