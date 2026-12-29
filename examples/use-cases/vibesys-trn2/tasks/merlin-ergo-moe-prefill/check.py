"""Accuracy: the candidate's output planes equal the pristine kernel's bit for bit."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab  # noqa: E402

report = ab.run(Path.cwd(), rounds=1, cases="4096:real,4096:hot,4096:uniform,1024:real", wfmt="e4m1,fp8", iters=2)
print(json.dumps(report, indent=1))
sys.exit(0 if report and all(r["bitwise_equal"] for r in report.values()) else 1)
