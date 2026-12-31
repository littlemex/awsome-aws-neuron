"""Writes the evidence of one run of this example to <job>-result.json.

This example runs on a single EC2 instance (no Kubernetes, no orchestrator), so it cannot use
../../../common/run_example.py, which collects its evidence from a kubectl context. This script collects the
same kind of evidence by other means, and writes a result file with the same spirit: the git commit of this
checkout and whether this example's files were committed (tree_clean), the pinned upstream commit that was
actually checked out and whether that checkout carries no local changes, the instance type, the key package
versions, the example's own checks (including that the Generator actually produced device-side transformer
calls, not just a file), and the SHA-256 of every script this example ships, compared against the checkout.

Run with the same Python (and venv) that ran the example, so that package versions are read correctly:

    $VENV_PYTHON write_result.py --out <result.json> --started <iso> --finished <iso> \
        --merlin-repo <path> --merlin-commit-pin <sha> --merlin-branch <branch> \
        --generate-exit-code <int> --generate-log <path> --out-image <path>
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHIPPED_SCRIPTS = ("run.sh", "write_result.py")
PACKAGES = ("torch", "libtorch-neuronx-lite", "neuronx-cc", "nki", "diffusers", "transformers",
            "safetensors", "numpy", "accelerate", "psutil")
EXPECTED_SIZE = (832, 480)  # --width 832 --height 480, as run.sh calls neuron.generate
# This fork's generate.py says "incl. VAE decode" whether the decode ran on the host CPU or (COSMOS3_VAE_NEURON=1,
# run.sh's default) on the device -- upstream main (pinned before this fork) said "incl. CPU VAE decode" instead.
WROTE_LINE = re.compile(r"wrote .*\(full request incl\. VAE decode")
E2E_LINE = re.compile(r"E2E (\{.*\})")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def version(name: str):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def git(repo: Path, *args: str) -> str:
    """A provenance-critical git call: raises loudly on failure instead of silently reporting "clean"."""
    done = subprocess.run(["git", "-C", str(repo)] + list(args), check=True, capture_output=True, text=True)
    return done.stdout.strip()


def repo_root() -> Path:
    return Path(git(HERE, "rev-parse", "--show-toplevel"))


def instance_type():
    """Best-effort IMDSv2 lookup; the link-local metadata endpoint is unaffected by VPC Block Public Access."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request("http://169.254.169.254/latest/api/token", method="PUT",
                                      headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        token = opener.open(req, timeout=2).read().decode()
        req = urllib.request.Request("http://169.254.169.254/latest/meta-data/instance-type",
                                      headers={"X-aws-ec2-metadata-token": token})
        return opener.open(req, timeout=2).read().decode().strip()
    except OSError:
        return None


def image_facts(path: Path) -> dict:
    """Decodes the PNG and reports its size and whether it is a flat/constant image (a blank placeholder would be)."""
    if not path.exists():
        return {"exists": False}
    facts = {"exists": True, "bytes": path.stat().st_size, "sha256": sha256(path)}
    try:
        from PIL import Image

        with Image.open(path) as im:
            facts["size"] = list(im.size)
            extrema = im.convert("L").getextrema()
            facts["constant"] = extrema[0] == extrema[1]
    except Exception as e:  # noqa: BLE001 -- a decode failure is itself evidence, recorded, not fatal here
        facts["decode_error"] = str(e)
    return facts


def device_calls(log_text: str) -> dict:
    """Parses the last "E2E {...}" line neuron/generate.py prints: proof that transformer calls actually ran
    (as opposed to the process merely exiting 0), with the device time they took."""
    matches = [m.group(1) for m in E2E_LINE.finditer(log_text)]
    if not matches:
        return {}
    try:
        return json.loads(matches[-1])
    except json.JSONDecodeError:
        return {}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="path to write <job>-result.json")
    p.add_argument("--started", required=True)
    p.add_argument("--finished", required=True)
    p.add_argument("--merlin-repo", required=True, help="path to the merlin checkout that ran")
    p.add_argument("--merlin-commit-pin", required=True, help="the commit run.sh asked to be checked out")
    p.add_argument("--merlin-branch", default="", help="documentation only: the fork branch MERLIN_COMMIT is the tip of")
    p.add_argument("--generate-exit-code", required=True, type=int)
    p.add_argument("--generate-log", required=True, help="log of the neuron.generate run")
    p.add_argument("--out-image", required=True, help="the image neuron.generate was asked to write")
    p.add_argument("--allow-dirty", action="store_true", help="record tree_clean: false instead of refusing")
    a = p.parse_args()

    root = repo_root()
    example_rel = HERE.relative_to(root).as_posix()
    tree_clean = git(root, "status", "--porcelain", "--", example_rel) == ""
    if not tree_clean and not a.allow_dirty:
        sys.exit(f"[ERROR] {example_rel} has uncommitted changes; commit them, or pass --allow-dirty "
                 "for a run whose result records tree_clean: false")

    merlin_repo = Path(a.merlin_repo)
    merlin_commit = git(merlin_repo, "rev-parse", "HEAD")
    merlin_clean = git(merlin_repo, "status", "--porcelain") == ""
    image = image_facts(Path(a.out_image))
    log_text = Path(a.generate_log).read_text(errors="replace") if Path(a.generate_log).exists() else ""
    e2e = device_calls(log_text)
    inst_type = instance_type()

    checks = {
        "neuron_sdk_present": all(version(n) for n in ("torch", "libtorch-neuronx-lite", "nki")),
        "merlin_commit_matches_pin": merlin_commit == a.merlin_commit_pin,
        "merlin_tree_clean": merlin_clean,
        "generate_exit_zero": a.generate_exit_code == 0,
        "output_image_written": image.get("exists") is True and image.get("bytes", 0) > 0,
        "output_image_expected_size": image.get("size") == list(EXPECTED_SIZE),
        "output_image_not_constant": image.get("constant") is False,
        "device_transformer_calls_ran": e2e.get("calls", 0) > 0 and e2e.get("transformer_s", 0) > 0,
        "wrote_full_request_line": bool(WROTE_LINE.search(log_text)),
    }
    if inst_type is not None:
        checks["instance_type_is_trn2_3xlarge"] = inst_type == "trn2.3xlarge"
    result = {
        "example": example_rel,
        "commit": git(root, "rev-parse", "HEAD"),
        "tree_clean": tree_clean,
        "started": a.started,
        "finished": a.finished,
        "orchestrator": "EC2",
        "instance_type": inst_type,
        "merlin": {
            "repo": "https://github.com/littlemex/merlin",
            "branch": a.merlin_branch,
            "pinned_commit": a.merlin_commit_pin,
            "checked_out_commit": merlin_commit,
            "tree_clean": merlin_clean,
        },
        "generate": {
            "exit_code": a.generate_exit_code,
            "image": image,
            "device_e2e": e2e,
        },
        "packages": {n: v for n in PACKAGES if (v := version(n))},
        "checks": checks,
        "scripts_sha256": {name: sha256(HERE / name) for name in SHIPPED_SCRIPTS},
    }
    result["passed"] = all(v is True for v in checks.values())

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"[RUN] result: {out_path}")
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
