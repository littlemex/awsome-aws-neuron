"""Collects the rounds of ab.sh into one result: per configuration, the median of the per-round medians on each side,
their range, the change, and whether head's output planes are bitwise equal to base's; plus the checks.

  python3 result.py --work /work --rounds 5 --base <sha> --head <sha> --out /work/result.json
"""

import argparse
import hashlib
import json
import os
import statistics

import torch

KERNEL = "merlin/serving/ergo/neuron/ops/moe_prefill_nki.py"


def main():
    ap = argparse.ArgumentParser()
    for a in ("--work", "--base", "--head", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--rounds", type=int, required=True)
    o = ap.parse_args()
    us, meta = {}, {}
    for r in range(1, o.rounds + 1):
        for side in ("base", "head"):
            for row in json.load(open(os.path.join(o.work, "res", f"r{r}-{side}.json"))):
                us.setdefault((row["config"], side), []).append(row["us_median"])
                meta[row["config"]] = {k: row[k] for k in ("weights", "pipe", "T", "routing", "items_per_program")}
    configs, equal = [], {}
    for name, m in meta.items():
        b, h = us.get((name, "base"), []), us.get((name, "head"), [])
        ob = torch.load(os.path.join(o.work, "outs", f"{name}-base.pt"))
        oh = torch.load(os.path.join(o.work, "outs", f"{name}-head.pt"))
        equal[name] = bool(torch.equal(ob, oh))
        mb, mh = statistics.median(b), statistics.median(h)
        configs.append(dict(config=name, **m, rounds=[len(b), len(h)], base_us=round(mb, 1),
                            base_range_us=[min(b), max(b)], head_us=round(mh, 1), head_range_us=[min(h), max(h)],
                            change_pct=round(100 * (mh / mb - 1), 2), bitwise_equal=equal[name]))
    sha = {s: hashlib.sha256(open(os.path.join(o.work, s, KERNEL), "rb").read()).hexdigest() for s in ("base", "head")}
    checks = {
        "every_config_measured_every_round": all(c["rounds"] == [o.rounds, o.rounds] for c in configs),
        "head_output_bitwise_equal_to_base": all(equal.values()),
        "head_changes_the_kernel_file": sha["base"] != sha["head"],
    }
    result = dict(merlin_base=o.base, merlin_head=o.head, kernel_file_sha256=sha, rounds=o.rounds,
                  timing="median of per-round medians; each round times ITERS calls, each completed by reading back "
                         "one element (wall clock, one logical NeuronCore)",
                  configs=configs, checks=checks)
    json.dump(result, open(o.out, "w"), indent=1)


if __name__ == "__main__":
    main()
