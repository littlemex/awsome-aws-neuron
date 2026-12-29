"""Benchmark: geometric mean of candidate time over pristine time on the served path (lower is better)."""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--output-json", required=True, type=Path)
a = p.parse_args()
report = ab.run(Path.cwd(), rounds=2, cases="4096:real,4096:hot,1024:real", wfmt="e4m1", iters=20)
print(json.dumps(report, indent=1))
if not all(r["bitwise_equal"] for r in report.values()):
    sys.exit("outputs differ from the pristine kernel: no reading")
ratio = math.exp(sum(math.log(r["head_us"] / r["base_us"]) for r in report.values()) / len(report))
with a.output_json.open("x") as f:
    json.dump({"time_ratio": round(ratio, 5), "configs": report}, f)
