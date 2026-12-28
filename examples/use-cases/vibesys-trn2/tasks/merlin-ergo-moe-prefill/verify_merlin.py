"""Re-measure a result on a machine its agent never touched: all configurations, five alternating rounds.

    verify_merlin.py --bundle result.bundle --ref vibesys/result/<task> --out verify.json
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--bundle", required=True)
p.add_argument("--ref", required=True)
p.add_argument("--rounds", type=int, default=5)
p.add_argument("--out", required=True, type=Path)
a = p.parse_args()
repo = Path(tempfile.mkdtemp(prefix="bundle-")) / "r"
# The bundle holds only what the run added to the pristine checkout's commit.
subprocess.run(["git", "clone", "-q", "--mirror", str(ab.BASE), str(repo)], check=True)
subprocess.run(["git", "-C", str(repo), "fetch", "-q", str(Path(a.bundle).resolve()), "+refs/*:refs/run/*"], check=True)
ref = a.ref if a.ref.startswith("refs/") or len(a.ref) >= 7 and all(c in "0123456789abcdef" for c in a.ref) \
    else f"refs/run/heads/{a.ref}"


def git(*args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


commit = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
candidate = Path(tempfile.mkdtemp(prefix="cand-"))
hashes = {}
for name in ab.KERNELS:
    path = f"{ab.OPS}/{name}"
    if not git("ls-tree", commit, "--", path).startswith((b"100644 blob", b"100755 blob")):
        raise SystemExit(f"refused: {path} is not a regular file at {commit}")
    data = git("show", f"{commit}:{path}")
    (candidate / ab.OPS).mkdir(parents=True, exist_ok=True)
    (candidate / path).write_bytes(data)
    hashes[name] = hashlib.sha256(data).hexdigest()
report = ab.run(candidate, rounds=a.rounds, cases="4096:real,4096:hot,4096:uniform,1024:real",
                wfmt="e4m1,e4m1-nopipe,fp8", iters=30)
a.out.write_text(json.dumps({"commit": commit, "rounds": a.rounds, "kernel_sha256": hashes,
                             "configs": report}, indent=1))
print(a.out.read_text())
sys.exit(0 if all(r["bitwise_equal"] for r in report.values()) else 1)
