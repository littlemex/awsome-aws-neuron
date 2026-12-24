"""Prints the evidence of one example run as a single line, "[RESULT] <json>", for run_example.py to collect.

Runs inside the example's pod, after the example has written its result file. It adds what only the pod can see:
the SHA-256 of every script it was given, so the collector can prove that the pod ran the files of the checkout,
and the versions of the packages that decide whether the run reproduces.

If the result file has a top-level "detail" key, it is removed before printing "[RESULT] ..." and printed
separately as its own "[DETAIL] <json>" line instead. This is how an example keeps its own result a few dozen
lines (the evidence AGENTS.md asks for) while still shipping its full step-by-step/dispatch-level records:
those go under "detail", and run_example.py writes that line to a file beside the log instead of the result file.
An example with nothing bulky to report has no "detail" key and this is a no-op.

  python3 result_line.py <result.json> <scripts directory>
"""

import glob
import hashlib
import json
import os
import sys
from importlib import metadata

PACKAGES = ("torch", "torch-neuronx", "libneuronxla", "neuronx-cc", "transformers", "trl", "accelerate", "datasets",
            "sglang", "torchtitan", "torchao", "torchao-neuron", "torchtitan-neuron", "miles", "jax", "jax-neuronx",
            "vllm", "vllm-neuron", "ray")


def version(name: str):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main() -> None:
    result_file, scripts_dir = sys.argv[1], sys.argv[2]
    with open(result_file) as f:
        result = json.load(f)
    # A ConfigMap volume holds each file as a symlink into a hidden ..data directory; the glob skips the hidden entries.
    result["scripts_sha256"] = {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest()
                                for p in sorted(glob.glob(os.path.join(scripts_dir, "*"))) if os.path.isfile(p)}
    result["packages"] = {n: v for n in PACKAGES if (v := version(n))}
    detail = result.pop("detail", None)
    if detail is not None:
        print("[DETAIL] " + json.dumps(detail, separators=(",", ":")), flush=True)
    print("[RESULT] " + json.dumps(result, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
