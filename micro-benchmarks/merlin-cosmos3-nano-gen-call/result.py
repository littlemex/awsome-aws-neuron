"""Combines the rounds of ab.sh: per call the median time of each side, the error of each side against the FP32 CPU
reference, and the checks."""

import argparse
import json
import math
import os
import statistics
from pathlib import Path

import torch


def rel(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float((a - b).norm() / b.norm()) if bool(torch.isfinite(a).all()) else math.inf


def main():
    ap = argparse.ArgumentParser()
    for k in ("--work", "--base", "--head", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--rounds", type=int, required=True)
    a = ap.parse_args()
    w = Path(a.work)
    load = lambda p: torch.load(p, weights_only=False)  # noqa: E731
    ms, err, step, equal, ranks = {}, {}, {}, {}, True
    for r in range(1, a.rounds + 1):
        d = {s: w / "res" / f"r{r}-{s}" for s in ("base", "head")}
        for s in d:
            for row in json.loads((d[s] / "times.json").read_text()):
                c = row["config"]
                name, i = c.rsplit("-", 1)
                ms.setdefault(c, {}).setdefault(s, []).append(row["ms"])
                err.setdefault(c, {}).setdefault(s, []).append(rel(load(d[s] / f"{c}.pt"), load(w / "fx" / f"{name}_fp32.pt")[int(i)]))
            hashes = [json.loads((d[s] / f"times.json.rank{k}").read_text()) for k in range(4)]
            ranks &= all(None not in h and len(set(h)) == 1 for h in zip(*hashes)) and bool(hashes[0])
        for c in ms:
            b, h = (load(d[s] / f"{c}-steps.pt") for s in ("base", "head"))
            step[c] = max([step.get(c, 0.0)] + [rel(y, x) for x, y in zip(b, h)])
            equal[c] = equal.get(c, True) and all(torch.equal(x, y) for x, y in zip(b, h))
    calls = []
    for c, s in ms.items():
        b, h = statistics.median(s["base"]), statistics.median(s["head"])
        calls.append(dict(call=c, base_ms=round(b, 2), base_range_ms=[round(min(s["base"]), 2), round(max(s["base"]), 2)],
                          head_ms=round(h, 2), head_range_ms=[round(min(s["head"]), 2), round(max(s["head"]), 2)],
                          change_pct=round(100 * (h / b - 1), 2), base_rel_fp32=round(max(err[c]["base"]), 5),
                          head_rel_fp32=round(max(err[c]["head"]), 5), head_rel_base=round(step[c], 5), bitwise_equal=equal[c]))
    checks = {
        "every_call_measured_every_round": all(len(v) == a.rounds for s in ms.values() for v in s.values()),
        "head_error_vs_fp32_at_most_1.1x_base": all(c["head_rel_fp32"] <= 1.1 * c["base_rel_fp32"] for c in calls),
        "head_agrees_with_base_on_every_timed_call": all(c["head_rel_base"] <= 2.5 * c["base_rel_fp32"] for c in calls),
        "ranks_hold_identical_states": ranks,
    }
    Path(a.out).write_text(json.dumps(dict(
        merlin_base=a.base, merlin_head=a.head, base_flags=os.environ.get("BASE_FLAGS", ""),
        head_flags=os.environ.get("HEAD_FLAGS", ""), rounds=a.rounds, reps=int(os.environ["REPS"]),
        timing="wall clock of one transformer call on rank 0, prompt K/V cached; median of the per-round medians",
        calls=calls, checks=checks), indent=1))


if __name__ == "__main__":
    main()
