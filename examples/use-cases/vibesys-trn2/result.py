#!/usr/bin/env python3
"""The verifier container of kubernetes/vibesys-job.yaml: re-measures what the optimizer container left in /out and
writes the example's result and checks for ../../common/result_line.py.

  result.py <out directory> <result.json>

Exits 1 when there is nothing to measure or a check fails; the result file is written either way.
"""
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

TASK = os.environ.get("TASK") or "dense-qwen3-0.6b-trn2"
PREFIX = Path(os.environ.get("PREFIX") or "/opt/vibesys-trn2")


def optimizer_cost_usd(log):
    """The model cost Claude Code reported for the run, or None."""
    cost = None
    if log.is_file():
        for line in log.read_text(errors="replace").splitlines():
            if '"type":"result"' in line:
                try:
                    cost = json.loads(line).get("total_cost_usd", cost)
                except ValueError:
                    pass
    return cost


def checks_of(report, optimizer_status, neuron):
    """Every one must be true for the run to pass. `report` is verify.py's (or {} when it did not run)."""
    best, base = report.get("best_ms", {}), report.get("baseline_ms", {})
    return {
        "device_is_neuron": neuron,
        "optimizer_promoted_a_kernel": optimizer_status == "0",
        "verifier_measured": report.get("verdict") == "measured",
        "kernel_passes_accuracy": report.get("best_accuracy", {}).get("correctness", {}).get("status") == "pass",
        "faster_than_first_correct_kernel": bool(best and base and best["median"] < base["median"]),
    }


def main():
    out, result_file = Path(sys.argv[1]), Path(sys.argv[2])
    status = (out / "optimize.rc").read_text().strip() if (out / "optimize.rc").is_file() else "missing"
    report = {}
    bundle = out / "result.bundle"
    if status == "0" and bundle.is_file():
        verify = Path(__file__).with_name("verify.py")
        subprocess.run([sys.executable, str(verify), "--bundle", str(bundle), "--task", TASK,
                        "--tasks", str(PREFIX / "vibesys/examples/kernels/megakernels"),
                        "--runs", os.environ.get("VERIFY_RUNS") or "5", "--out", str(out / "verify.json")])
        if (out / "verify.json").is_file():
            report = json.loads((out / "verify.json").read_text())
    neuron_ls = out / "neuron-ls.txt"
    checks = checks_of(report, status, neuron_ls.is_file() and "trn" in neuron_ls.read_text())
    result = {"task": TASK, "model": os.environ.get("MODEL") or os.environ.get("CLAUDE_MODEL"),
              "budget": os.environ.get("BUDGET"), "optimizer_exit": status,
              "optimizer_cost_usd": optimizer_cost_usd(out / "claude.jsonl"),
              "best_commit": report.get("best"), "baseline_commit": report.get("baseline"),
              "best_ms": report.get("best_ms"), "baseline_ms": report.get("baseline_ms"), "checks": checks}
    result_file.write_text(json.dumps(result, indent=1))
    # The Pod's volume goes with the Pod: the work travels in the log, and run.sh takes it out of it.
    if bundle.is_file():
        print("-----BEGIN RESULT BUNDLE-----")
        print(base64.encodebytes(bundle.read_bytes()).decode(), end="")
        print("-----END RESULT BUNDLE-----")
    for name in ("verify.json", "result-log.txt"):
        if (out / name).is_file():
            print(f"===== {name} =====\n{(out / name).read_text(errors='replace')}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
