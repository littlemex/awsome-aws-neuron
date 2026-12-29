"""Runs one example on the current kubectl context and writes the evidence of the run to a result file.

Each example's run.sh calls this with its manifest and the files the pods mount. It creates the ConfigMap from those
files (plus result_line.py), applies the manifest, waits for the Job that carries the evidence, and builds one JSON
document from three sources:

  - the checkout: the git commit, and whether the example's files differ from that commit;
  - the cluster: the node's instance type and capacity type, the image digests, and the Kubernetes version;
  - the pod: the "[RESULT]" line that result_line.py prints, with the example's own checks.

The run passes when the Job completed, the pod printed exactly one "[RESULT]" line with at least one check of the
example, every check is true, and every script the pod ran has the SHA-256 of the file in the checkout. The document
is written to $RESULT_DIR/<job>-result.json and printed; the logs of every pod of the manifest go beside it. Only the
Python standard library, git and kubectl are needed.

The manifest may hold several objects (a Service and two Jobs, for example). Every object in it is deleted before the
run and, unless KEEP=1, after it, together with the ConfigMap.

Environment:
  KUBE_CONTEXT   kubectl context (default: the current context)
  NAMESPACE      namespace (default: the context's namespace)
  RESULT_DIR     where the result and the logs are written (default: ~/awsome-aws-neuron-results)
  NODE_SELECTOR  key=value: run the Jobs only on nodes with this label, and tolerate a taint with the same key (for a
                 node group that is reserved for one purpose)
  KEEP=1         keep the manifest's objects and the ConfigMap afterwards
  ALLOW_DIRTY=1  run even when the example or examples/common has uncommitted changes (tree_clean is then false)
  and any variable an example's run.sh passes with --pass-env or --placeholder
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
# <account>.dkr.ecr[-fips].<region>.amazonaws.com[.cn] and the dual-stack <account>.dkr-ecr[-fips].<region>.on.aws
PRIVATE_REGISTRY = re.compile(r"^[0-9]{12}\.dkr[.-]ecr(-fips)?\.[a-z0-9-]+\.(amazonaws\.com(\.cn)?|on\.aws)/")
# A 12-digit number outside a hex string (an image digest) is taken to be an account ID.
ACCOUNT_ID = re.compile(r"(?<![0-9a-f])[0-9]{12}(?![0-9a-f])")
JOB_UID_LABEL = "batch.kubernetes.io/controller-uid"


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def kubectl(*args: str, input_text: str = None, check: bool = True) -> str:
    cmd = ["kubectl"]
    if os.environ.get("KUBE_CONTEXT"):
        cmd += ["--context", os.environ["KUBE_CONTEXT"]]
    if os.environ.get("NAMESPACE"):
        cmd += ["--namespace", os.environ["NAMESPACE"]]
    done = subprocess.run(cmd + list(args), input=input_text, capture_output=True, text=True)
    if check and done.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout if done.returncode == 0 else ""


def kubectl_json(*args: str) -> dict:
    out = kubectl(*args, "-o", "json", check=False)
    return json.loads(out) if out else {}


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO)] + list(args), capture_output=True, text=True, check=True).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# kubectl set env only knows these kinds; passing a manifest that also holds e.g. a Service makes
# the whole call fail with "the object is not a pod or does not have a pod template", even though
# that Service document would otherwise pass through untouched. Split those out first.
POD_TEMPLATE_KINDS = {"cronjob", "daemonset", "deployment", "job", "pod", "replicaset", "replicationcontroller",
                       "statefulset"}


def set_env(manifest: str, name: str, value: str) -> str:
    docs = [d for d in re.split(r"(?m)^---\s*$", manifest) if d.strip()]
    kinds = [re.search(r"(?m)^kind:\s*(\S+)", d).group(1).lower() for d in docs]
    targets = [i for i, k in enumerate(kinds) if k in POD_TEMPLATE_KINDS]
    if not targets:
        return manifest
    patched = kubectl("set", "env", "--local", "-f", "-", f"{name}={value}", "-o", "yaml",
                       input_text="\n---\n".join(docs[i] for i in targets))
    # "kubectl set env --local" prints nothing, with exit 0, when the value given is already every target
    # document's own value for that variable (nothing changed) - not just when nothing matches. re.split on an
    # empty string gives [""], which the strip() filter above drops to [], so patched_docs is then empty too and
    # zip(targets, patched_docs) iterates zero times below: that no-op leaves every doc in docs untouched, rather
    # than being read as "every target document was removed".
    patched_docs = [d for d in re.split(r"(?m)^---\s*$", patched) if d.strip()]
    for i, d in zip(targets, patched_docs):
        docs[i] = d
    return "\n---\n".join(docs)


def manifest_objects(manifest: str) -> list:
    # kubectl prints one JSON document per object of a multi-document manifest.
    text, objects, at = kubectl("create", "--dry-run=client", "-o", "json", "-f", "-", input_text=manifest), [], 0
    decoder = json.JSONDecoder()
    while text[at:].strip():
        obj, end = decoder.raw_decode(text[at:].lstrip())
        at += len(text[at:]) - len(text[at:].lstrip()) + end
        objects += obj["items"] if obj.get("kind") == "List" else [obj]
    return objects


def place(manifest: str, selector: str) -> str:
    """Pins the pods of every Job to nodes with the label key=value, and tolerates a taint with the same key."""
    key, _, value = selector.partition("=")
    if not key or not value:
        raise RuntimeError(f"NODE_SELECTOR must be key=value, got {selector!r}")
    objects = manifest_objects(manifest)
    for o in objects:
        if o["kind"] == "Job":
            spec = o["spec"]["template"]["spec"]
            spec.setdefault("nodeSelector", {})[key] = value
            spec.setdefault("tolerations", []).append({"key": key, "operator": "Exists"})
    return "\n---\n".join(json.dumps(o) for o in objects)


def job_state(job: str) -> str:
    """Complete, Failed, or "" while the Job runs (or the API does not answer)."""
    for c in kubectl_json("get", "job", job).get("status", {}).get("conditions", []):
        if c.get("type") in ("Complete", "Failed") and c.get("status") == "True":
            return c["type"]
    return ""


def job_pods(job: str) -> list:
    uid = kubectl_json("get", "job", job).get("metadata", {}).get("uid")
    if not uid:
        return []
    pods = kubectl_json("get", "pods", "-l", f"{JOB_UID_LABEL}={uid}").get("items", [])
    return sorted(pods, key=lambda p: p["metadata"]["creationTimestamp"])


def pod_log(pod: dict, failed: list) -> str:
    """The log of every container of the pod. A container whose log cannot be read after 3 tries is added to failed."""
    name = pod["metadata"]["name"]
    parts = []
    for c in pod["spec"]["containers"]:
        parts.append(f"===== pod/{name} container/{c['name']} =====\n")
        for attempt in range(3):
            try:
                parts.append(kubectl("logs", name, "-c", c["name"]))
                break
            except RuntimeError as e:
                if attempt == 2:
                    failed.append(f"pod/{name} container/{c['name']}: {e}")
                    parts.append("[RUN] the log could not be read\n")
                else:
                    time.sleep(10)
    return "".join(parts)


def interrupted(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def node_facts(node_name: str) -> dict:
    # A user with namespace-only access cannot read nodes; the result then has no node facts.
    labels = kubectl_json("get", "node", node_name).get("metadata", {}).get("labels", {})
    facts = {"instance_type": labels.get("node.kubernetes.io/instance-type"),
             "capacity_type": labels.get("eks.amazonaws.com/capacityType") or labels.get("karpenter.sh/capacity-type")}
    return {k: v for k, v in facts.items() if v}


def main() -> None:
    # SIGTERM and SIGHUP (a closed terminal) clean up like Ctrl-C does.
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    try:
        run()
    except RuntimeError as e:
        sys.exit(f"[ERROR] {e}")


def run() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--job-file", required=True, help="manifest, relative to the example directory")
    p.add_argument("--job", help="the Job whose pod prints the [RESULT] line (default: the manifest's only Job)")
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
        if name not in manifest:
            sys.exit(f"[ERROR] {a.job_file} has no placeholder {name}")
        manifest = manifest.replace(name, os.environ[name])
    for name in a.pass_env:
        if os.environ.get(name):
            manifest = set_env(manifest, name, os.environ[name])
    if os.environ.get("NODE_SELECTOR"):
        manifest = place(manifest, os.environ["NODE_SELECTOR"])
    objects = [(o["kind"].lower(), o["metadata"]["name"]) for o in manifest_objects(manifest)]
    jobs = [n for k, n in objects if k == "job"]
    job = a.job or (jobs[0] if len(jobs) == 1 else None)
    if job not in jobs:
        sys.exit(f"[ERROR] pass --job with one of the manifest's Jobs: {', '.join(jobs) or 'none'}")
    files = [example / f for f in a.file] + [HERE / "result_line.py"]
    out_dir = Path(os.environ.get("RESULT_DIR") or Path.home() / "awsome-aws-neuron-results").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    result_file = out_dir / f"{job}-result.json"
    # A run that is refused below must not leave the result of an earlier run in place.
    result_file.unlink(missing_ok=True)
    tree_clean = git("status", "--porcelain", "--", rel, "examples/common") == ""
    if not tree_clean and os.environ.get("ALLOW_DIRTY") != "1":
        sys.exit(f"[ERROR] {rel} or examples/common has uncommitted changes; commit them, or set ALLOW_DIRTY=1 "
                 "for a run whose result records tree_clean: false")

    for other in jobs:
        if kubectl_json("get", "job", other).get("status", {}).get("active"):
            sys.exit(f"[ERROR] job/{other} is still running; wait for it or delete it first")
    # Foreground deletion returns once the Jobs' pods are gone, so that no pod of an earlier run holds NeuronCores.
    for kind, name in objects:
        kubectl("delete", kind, name, "--ignore-not-found", "--wait=true", "--cascade=foreground")
    kubectl("delete", "configmap", a.configmap, "--ignore-not-found", "--wait=true")

    result = {"example": rel, "commit": git("rev-parse", "HEAD"), "tree_clean": tree_clean, "started": now()}
    lines, log_file, log_failed = [], None, []
    try:
        kubectl("create", "configmap", a.configmap, *[f"--from-file={f}" for f in files])
        kubectl("apply", "-f", "-", input_text=manifest)
        print(f"[RUN] job/{job} started at {result['started']}; waiting up to {a.timeout} s", flush=True)

        deadline, state, phases = time.monotonic() + a.timeout, "", {}
        while time.monotonic() < deadline:
            state = job_state(job)
            if state:
                break
            # When another Job of the manifest (the other side of the run) failed, the evidence Job cannot pass.
            if any(job_state(j) == "Failed" for j in jobs if j != job):
                print(f"[RUN] {now()} a Job of the manifest failed; stopping the wait", flush=True)
                break
            for j in jobs:
                for pod in job_pods(j):
                    phase = pod.get("status", {}).get("phase")
                    if phases.get(pod["metadata"]["name"]) != phase:
                        phases[pod["metadata"]["name"]] = phase
                        print(f"[RUN] {now()} pod/{pod['metadata']['name']} {phase}", flush=True)
            time.sleep(15)
        result["finished"] = now()
        result["job_succeeded"] = state == "Complete"
        result["jobs"] = {j: job_state(j) or "running" for j in jobs}

        pods = {j: job_pods(j) for j in jobs}
        pod = pods[job][-1] if pods[job] else None
        if pod and pod["spec"].get("nodeName"):
            result["node"] = node_facts(pod["spec"]["nodeName"])
        result["images"] = sorted({ACCOUNT_ID.sub("<account>", PRIVATE_REGISTRY.sub("<private-ecr>/", c.get("imageID", "")))
                                   for ps in pods.values() for p_ in ps
                                   for c in p_.get("status", {}).get("containerStatuses", []) if c.get("imageID")})
        result["kubernetes"] = kubectl_json("version").get("serverVersion", {}).get("gitVersion")

        evidence_log = "".join(pod_log(p_, log_failed) for p_ in pods[job][-1:])
        log = evidence_log + "".join(pod_log(p_, log_failed) for j in jobs if j != job for p_ in pods[j][-1:])
        log_file = out_dir / f"{job}-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.log"
        log_file.write_text(log)
        result["log_file"] = log_file.name
        if log_failed:
            result["log_not_read"] = log_failed
        lines = [l for l in evidence_log.splitlines() if l.startswith("[RESULT] ")]
        pod_result = json.loads(lines[0][len("[RESULT] "):]) if len(lines) == 1 else {}
        shipped = {f.name: sha256(f) for f in files}
        example_checks = pod_result.pop("checks", {})
        checks = {**example_checks, "scripts_match_checkout": pod_result.pop("scripts_sha256", None) == shipped}
        # The pod's fields add to the result; they cannot replace what the host measured.
        result.update({k: v for k, v in pod_result.items() if k not in result})
        result["checks"] = checks
        result["scripts_sha256"] = shipped
    finally:
        result.setdefault("finished", now())
        result.setdefault("job_succeeded", False)
        result.setdefault("checks", {})
        result["passed"] = (result["job_succeeded"] is True and len(lines) == 1 and len(result["checks"]) >= 2
                            and all(v is True for v in result["checks"].values())
                            and "Failed" not in result.get("jobs", {}).values())
        result_file.write_text(json.dumps(result, indent=2) + "\n")
        if log_failed:
            print("[RUN] some logs could not be read; the objects are kept so that they can be read again", flush=True)
        if os.environ.get("KEEP") != "1" and not log_failed:
            for kind, name in objects:
                kubectl("delete", kind, name, "--ignore-not-found", "--wait=false", check=False)
            kubectl("delete", "configmap", a.configmap, "--ignore-not-found", check=False)
    print(result_file.read_text(), end="")
    print(f"[RUN] result: {result_file}\n[RUN] full log: {log_file}")
    if len(lines) != 1:
        print(f"[ERROR] the pod printed {len(lines)} [RESULT] lines; exactly one is expected")
    print("[OK] passed" if result["passed"] else "[ERROR] not passed; see the checks above and the full log")
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
