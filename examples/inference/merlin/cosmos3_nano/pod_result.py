"""Writes the example's own result and checks for the EKS run: did merlin's Generator run on the device and give an image.

  python pod_result.py --exit-code 0 --out-dir /work/out --merlin /opt/cosmos3/merlin
"""

import argparse
import hashlib
import json
import os
import subprocess
from importlib import metadata
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exit-code", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--merlin", required=True)
    a = ap.parse_args()
    git = lambda *c: subprocess.run(["git", "-C", a.merlin, *c], check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    commit, clean = git("rev-parse", "HEAD"), git("status", "--porcelain") == ""
    image, png = {}, a.out_dir / "out.png"
    if png.exists():
        from PIL import Image

        with Image.open(png) as im:
            lo, hi = im.convert("L").getextrema()
            image = dict(size=list(im.size), constant=lo == hi, sha256=hashlib.sha256(png.read_bytes()).hexdigest())
    report = a.out_dir / "generate.json"
    runs = json.loads(report.read_text()).get("runs", []) if report.exists() else []
    last = runs[-1] if runs else {}
    checks = {
        "generate_exit_zero": a.exit_code == 0,
        "merlin_is_the_pinned_commit": commit == os.environ["MERLIN_COMMIT"] and clean,
        "device_transformer_calls_ran": last.get("calls", 0) > 0 and last.get("transformer_s", 0) > 0,
        "image_is_832x480_and_not_constant": image.get("size") == [832, 480] and image.get("constant") is False,
    }
    result = dict(merlin_commit=commit, model="nvidia/Cosmos3-Nano", model_revision=os.environ["MODEL_REVISION"],
                  image=image, generate={"device_transformer_calls": last.get("calls")},
                  example_packages={n: metadata.version(n) for n in ("libtorch-neuronx-lite", "nki", "diffusers")},
                  checks=checks)
    (a.out_dir / "result.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
