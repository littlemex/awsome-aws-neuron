"""Checks that a pull request's description proves its examples ran, from the commit the reader can check out.

Rules (AGENTS.md, "Reproducible test results"):
  - A pull request that changes anything other than Markdown under examples/ or architectures/ has, under
    "## Test Plan", a bash block that clones the repository and checks out a commit.
  - For every example directory it changes (examples/<category>/<name>), "## Test Results" holds the result file
    of that example's run.sh in a json block, with "passed": true.
  - Every pasted result file passed: "job_succeeded" and every check are the JSON value true, and so is
    "tree_clean". Its commit is the one the Test Plan checks out, it is in the pull request's history, and
    nothing in the example directory or in examples/common other than Markdown has changed since that commit.
  - The Test Plan runs the run.sh of every changed example.
  - A maintainer can waive the check with the label "test-results-exempt" (PR_LABELS).

The result file is self-reported; this checks what git can confirm, not that the run happened.

  PR_BODY=... PR_LABELS=... python3 check_test_results.py <base sha> <head sha>
"""

import json
import os
import re
import subprocess
import sys


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git"] + list(args), capture_output=True, text=True, check=check)


def section(body: str, title: str) -> str:
    m = re.search(rf"^## {re.escape(title)}[ \t]*\n(.*?)(?=^## |\Z)", body, re.M | re.S)
    return m.group(1) if m else ""


def blocks(text: str, lang: str) -> list:
    return re.findall(rf"^```{lang}[ \t]*\n(.*?)^```", text, re.M | re.S)


def main() -> int:
    base, head = sys.argv[1], sys.argv[2]
    body = os.environ.get("PR_BODY", "").replace("\r\n", "\n")
    if "test-results-exempt" in os.environ.get("PR_LABELS", "").split(","):
        print("[OK] waived by the label test-results-exempt")
        return 0
    changed = git("diff", "--name-only", f"{base}...{head}").stdout.split()
    functional = [f for f in changed if f.startswith(("examples/", "architectures/")) and not f.endswith(".md")]
    if not functional:
        print("[OK] no functional change under examples/ or architectures/; nothing to prove")
        return 0
    examples = sorted({"/".join(f.split("/")[:3]) for f in functional
                       if f.startswith("examples/") and not f.startswith("examples/common/") and f.count("/") >= 3})
    # An example that the pull request deletes has nothing to run.
    examples = [ex for ex in examples if git("cat-file", "-e", f"{head}:{ex}/run.sh", check=False).returncode == 0]
    errors = []

    plan = blocks(section(body, "Test Plan"), "bash")
    if not any("git clone" in b and "git checkout" in b for b in plan):
        errors.append("## Test Plan has no bash block that runs `git clone` and `git checkout <commit>`")
    plan_text = "\n".join(plan)
    plan_commits = set(re.findall(r"\b[0-9a-f]{40}\b", plan_text))
    for ex in examples:
        if f"{ex}/run.sh" not in plan_text and f"{ex.split('/')[-1]}/run.sh" not in plan_text:
            errors.append(f"{ex}: ## Test Plan does not run {ex}/run.sh")

    results = []
    for b in blocks(section(body, "Test Results"), "json"):
        try:
            r = json.loads(b)
        except json.JSONDecodeError as e:
            errors.append(f"a json block under ## Test Results does not parse: {e}")
            continue
        if isinstance(r, dict) and "example" in r:
            results.append(r)
    if any(f.startswith("examples/common/") for f in functional) and not results:
        errors.append("examples/common changed; ## Test Results needs the result file of at least one example")

    for ex in examples:
        if not any(r.get("example") == ex for r in results):
            errors.append(f"{ex}: no result file of its run.sh under ## Test Results")

    for r in results:
        before = len(errors)
        ex = str(r.get("example"))
        commit = str(r.get("commit", ""))
        checks = r.get("checks")
        if r.get("job_succeeded") is not True or not isinstance(checks, dict) or len(checks) < 2 \
                or any(v is not True for v in checks.values()):
            errors.append(f"{ex}: the Job did not succeed or a check is not true: {checks!r}")
        if commit not in plan_commits:
            errors.append(f"{ex}: the tested commit {commit[:12]} is not the commit the ## Test Plan checks out")
        if not re.fullmatch(r"[0-9a-f]{40}", commit) or git("cat-file", "-e", f"{commit}^{{commit}}", check=False).returncode:
            errors.append(f"{ex}: commit {commit!r} is not a commit of this repository")
            continue
        if git("merge-base", "--is-ancestor", commit, head, check=False).returncode:
            errors.append(f"{ex}: commit {commit[:12]} is not in this pull request's history")
            continue
        since = git("diff", "--name-only", commit, head, "--", ex, "examples/common", ":(exclude)*.md").stdout.split()
        if since:
            errors.append(f"{ex}: changed after the tested commit {commit[:12]}: {', '.join(since)}; run it again")
        if r.get("tree_clean") is not True:
            errors.append(f"{ex}: the run used uncommitted changes (tree_clean is not true)")
        if len(errors) == before:
            print(f"[OK] {ex}: passed at {commit[:12]}, unchanged since")

    for e in errors:
        print(f"[FAIL] {e}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
