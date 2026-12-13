"""Runs one example on the current kubectl context and writes the evidence of the run to a result file.

Each example's run.sh calls this with its Job manifest and the files the Job mounts. It creates the ConfigMap from
those files (plus result_line.py), starts the Job, waits for it, and builds one JSON document from three sources:

  - the checkout: the git commit, and whether the example's files differ from that commit;
  - the cluster: the node's instance type and capacity type, the image digests, and the Kubernetes version;
  - the pod: the "[RESULT]" line that result_line.py prints, with the example's own checks.

The run passes when the Job succeeded, every check of the example is true, and every script the pod ran has the
SHA-256 of the file in the checkout. The document is written to $RESULT_DIR/<job>-result.json and printed; the full
pod log goes beside it. Only the Python standard library, git and kubectl are needed.

Environment:
  KUBE_CONTEXT   kubectl context (default: the current context)
  NAMESPACE      namespace (default: the context's namespace)
  RESULT_DIR     where the result and the log are written (default: the current directory)
  KEEP=1         keep the Job and the ConfigMap afterwards
  and any variable an example's run.sh passes with --pass-env or --placeholder
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PRIVATE_REGISTRY = re.compile(r"^[0-9]{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com(\.cn)?/")


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def kubectl(*args: str, input_text: str = None, check: bool = True) -> str:
    cmd = ["kubectl"]
    if os.environ.get("KUBE_CONTEXT"):
        cmd += ["--context", os.environ["KUBE_CONTEXT"]]
    if os.environ.get("NAMESPACE"):
        cmd += ["--namespace", os.environ["NAMESPACE"]]
    done = subprocess.run(cmd + list(args), input=input_text, capture_output=True, text=True)
    if check and done.returncode != 0:
        sys.exit(f"[ERROR] kubectl {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO)] + list(args), capture_output=True, text=True, check=True).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--job-file", required=True, help="Job manifest, relative to the example directory")
    p.add_argument("--configmap", required=True)
    p.add_argument("--file", action="append", default=[], help="file mounted from the ConfigMap; repeat")
    p.add_argument("--placeholder", action="append", default=[],
                   help="NAME: replace NAME in the manifest with the environment variable NAME, which must be set")
    p.add_argument("--pass-env", action="append", default=[],
                   help="NAME: when the environment variable NAME is set, set it in the Job's containers too")
    p.add_argument("--timeout", type=int, default=3600, help="seconds to wait for the Job")
    a = p.parse_args()

    example = Path.cwd()
    rel = example.relative_to(REPO).as_posix()
    manifest = (example / a.job_file).read_text()
    for name in a.placeholder:
        if not os.environ.get(name):
            sys.exit(f"[ERROR] set {name}")
        manifest = manifest.replace(name, os.environ[name])
    for name in a.pass_env:
        if os.environ.get(name):
            manifest = kubectl("set", "env", "--local", "-f", "-", f"{name}={os.environ[name]}", "-o", "yaml",
                               input_text=manifest)
    job = re.search(r"^metadata:\n(?:  .*\n)*?  name: (\S+)", manifest, re.M).group(1)
    files = [example / f for f in a.file] + [HERE / "result_line.py"]
    out_dir = Path(os.environ.get("RESULT_DIR", ".")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {"example": rel, "commit": git("rev-parse", "HEAD"),
              "tree_clean": git("status", "--porcelain", "--", rel, "examples/common") == "",
              "started": now()}
    kubectl("delete", "job", job, "--ignore-not-found", "--wait=true")
    cm = kubectl("create", "configmap", a.configmap, "--dry-run=client", "-o", "yaml",
                 *[f"--from-file={f}" for f in files])
    kubectl("apply", "-f", "-", input_text=cm)
    kubectl("apply", "-f", "-", input_text=manifest)
    print(f"[RUN] job/{job} started at {result['started']}; waiting up to {a.timeout} s", flush=True)

    deadline, state = time.monotonic() + a.timeout, ""
    while time.monotonic() < deadline:
        state = kubectl("get", "job", job, "-o", "jsonpath={.status.succeeded}/{.status.failed}")
        if state not in ("/", ""):
            break
        time.sleep(15)
    result["finished"] = now()
    result["job_succeeded"] = state.startswith("1")

    pods = json.loads(kubectl("get", "pods", "-l", f"job-name={job}", "-o", "json"))["items"]
    pod = pods[-1] if pods else None
    if pod and pod["spec"].get("nodeName"):
        labels = json.loads(kubectl("get", "node", pod["spec"]["nodeName"], "-o", "json"))["metadata"]["labels"]
        result["node"] = {"instance_type": labels.get("node.kubernetes.io/instance-type"),
                          "capacity_type": labels.get("eks.amazonaws.com/capacityType"),
                          "neuron_devices": labels.get("aws.amazon.com/neuron.present")}
        result["node"] = {k: v for k, v in result["node"].items() if v}
        result["images"] = sorted({PRIVATE_REGISTRY.sub("<private-ecr>/", c.get("imageID", ""))
                                   for c in pod["status"].get("containerStatuses", [])})
    result["kubernetes"] = json.loads(kubectl("version", "-o", "json")).get("serverVersion", {}).get("gitVersion")

    log = kubectl("logs", pod["metadata"]["name"], "--all-containers", check=False) if pod else ""
    log_file = out_dir / f"{job}-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    log_file.write_text(log)
    lines = [l for l in log.splitlines() if l.startswith("[RESULT] ")]
    pod_result = json.loads(lines[-1][len("[RESULT] "):]) if lines else {}
    shipped = {f.name: sha256(f) for f in files}
    pod_result["checks"] = {**pod_result.get("checks", {}),
                            "scripts_match_checkout": pod_result.get("scripts_sha256") == shipped}
    pod_result.pop("scripts_sha256", None)
    result.update(pod_result)
    result["scripts_sha256"] = shipped
    result["passed"] = result["job_succeeded"] and bool(lines) and all(result["checks"].values())

    result_file = out_dir / f"{job}-result.json"
    result_file.write_text(json.dumps(result, indent=2) + "\n")
    print(result_file.read_text(), end="")
    print(f"[RUN] result: {result_file}\n[RUN] full log: {log_file}")
    if os.environ.get("KEEP") != "1":
        kubectl("delete", "job", job, "--ignore-not-found")
        kubectl("delete", "configmap", a.configmap, "--ignore-not-found")
    print("[OK] passed" if result["passed"] else "[ERROR] not passed; see the checks above and the full log")
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
