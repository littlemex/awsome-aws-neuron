#!/usr/bin/env python3
"""Re-measure a vibesys result on a machine its agent never touched.

    verify.py --bundle result.bundle --tasks PREFIX/vibesys/examples/kernels/megakernels --out verify.json

Takes only the candidate's own directory (<hw>/<workload>/) from the bundle, puts it into a pristine
copy of the task tree, checks accuracy and then times the best kernel and the baseline in turn, on
this machine, --runs times each. The baseline is the oldest commit of the result branch whose
submission passes the check (the task ships a stub, which cannot be timed).

The candidate is still Python imported by the evaluator: it could patch the evaluator in its own
process. Read the candidate diff before making a claim with these numbers.
"""
import argparse
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path


def git(repo, *args, binary=False):
    out = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout
    return out if binary else out.decode()


def candidate_files(repo, commit, directory):
    """{path: bytes} of regular files under `directory` at `commit`; anything else there is refused."""
    files = {}
    for line in git(repo, "ls-tree", "-r", commit, "--", directory).splitlines():
        meta, path = line.split("\t", 1)
        mode, kind, obj = meta.split()
        if kind != "blob" or mode not in ("100644", "100755") or ".." in Path(path).parts:
            raise SystemExit(f"refused: {path} at {commit[:12]} is not a regular file")
        files[path] = git(repo, "cat-file", "blob", obj, binary=True)
    return files


def tree_with(tasks, files, directory):
    """A fresh copy of the pristine task tree holding this candidate."""
    tree = Path(tempfile.mkdtemp(prefix="verify-")) / "tree"
    shutil.copytree(tasks, tree)
    shutil.rmtree(tree / directory, ignore_errors=True)
    for path, data in files.items():
        (tree / path).parent.mkdir(parents=True, exist_ok=True)
        (tree / path).write_bytes(data)
    return tree


def evaluate(tree, mode, task, timeout):
    """(passed, result) of one evaluator process. A benchmark writes a file of a new name."""
    command = [sys.executable, str(tree / ".vibesys/shared/evaluate.py"), mode, "--task", task]
    output = tree.parent / f"{uuid.uuid4().hex}.json"
    if mode == "benchmark":
        command += ["--output-json", str(output)]
    try:
        run = subprocess.run(command, cwd=tree, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, {"error": f"timed out after {timeout} s"}
    try:
        result = json.loads(output.read_text() if mode == "benchmark" else run.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        result = {"error": (run.stderr or run.stdout)[-2000:]}
    return run.returncode == 0, result


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bundle", required=True)
    p.add_argument("--tasks", required=True, type=Path, help="pristine example task tree")
    p.add_argument("--task", default="dense-qwen3-0.6b-trn2")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--best", help="commit to measure instead of the result branch's tip")
    p.add_argument("--baseline", help="commit to compare with, instead of the oldest that passes")
    a = p.parse_args()
    workload, _, hw = a.task.rpartition("-")
    directory = f"{hw}/{workload}"
    repo = Path(tempfile.mkdtemp(prefix="bundle-"))
    subprocess.run(["git", "clone", "-q", "--mirror", a.bundle, str(repo / "r")], check=True)
    repo = repo / "r"
    branch = f"refs/heads/vibesys/result/{a.task}"
    def resolve(ref):
        return git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}").strip()

    report = {"task": a.task, "best": resolve(a.best or branch), "runs": a.runs,
              "named_by_hand": bool(a.best or a.baseline)}
    commits = [resolve(a.baseline)] if a.baseline else \
        git(repo, "log", "--reverse", "--format=%H", report["best"], "--", directory).split()

    best = tree_with(a.tasks, candidate_files(repo, report["best"], directory), directory)
    report["candidate_sha256"] = {
        str(f.relative_to(best)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted((best / directory).rglob("*")) if f.is_file()}
    passed, report["best_accuracy"] = evaluate(best, "accuracy", a.task, 1800)
    if not passed:
        report["verdict"] = "best kernel fails the check"
        a.out.write_text(json.dumps(report, indent=1))
        return 1
    trees = {"best": best}
    for commit in commits:
        if commit == report["best"]:
            break
        tree = tree_with(a.tasks, candidate_files(repo, commit, directory), directory)
        ok, result = evaluate(tree, "accuracy", a.task, 1800)
        if ok:
            report["baseline"], report["baseline_accuracy"], trees["baseline"] = commit, result, tree
            break

    samples = {name: [] for name in trees}
    for _ in range(a.runs):
        for name, tree in trees.items():
            ok, result = evaluate(tree, "benchmark", a.task, 2400)
            samples[name].append(result.get("kernel_latency_ms") if ok else result)
            print(name, samples[name][-1], flush=True)
    report["samples_ms"] = samples
    for name, values in samples.items():
        numbers = [v for v in values if isinstance(v, (int, float))]
        if numbers:
            report[f"{name}_ms"] = {"n": len(numbers), "median": statistics.median(numbers),
                                    "min": min(numbers), "max": max(numbers)}
    complete = all(report.get(f"{n}_ms", {}).get("n") == a.runs for n in trees)
    report["verdict"] = "measured" if complete else "some benchmark runs gave no number"
    a.out.write_text(json.dumps(report, indent=1))
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
