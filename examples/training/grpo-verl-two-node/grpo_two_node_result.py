"""Writes the result file of the two-node verl run, for ../../common/result_line.py.

Combines examples/training/grpo-verl/verl_result.py's reading of the trainer's log (steps, gradient
norm, reward, the weight-sync timing and the "neuron_nixl applied policy step" lines that prove the
rollout loaded weights that came over NIXL) with micro-benchmarks/nccom-test-efa/nccom_test_result.py's
before/after EFA hardware-counter check and distinct-node check, which here must hold between the
trainer's head pod and the rollout's worker pod instead of a launcher and a worker running the same
collective.

  python3 grpo_two_node_result.py <train log> <number of steps> <environment.json>
    --head-before TEXT --head-after TEXT --worker-before TEXT --worker-after TEXT
    --head-node NAME --worker-node NAME --out <result.json>
"""

import argparse
import json
import math
import re

NUMBER = r"([-+]?(?:[0-9.]+(?:[eE][-+]?[0-9]+)?|nan|inf))"


def parse_counters(text: str) -> dict:
    counters = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
            counters[parts[0]] = int(parts[1])
    return counters


def bytes_delta(before: str, after: str) -> dict:
    b, a = parse_counters(before), parse_counters(after)
    return {name: a[name] - b.get(name, 0) for name in a if name.endswith("bytes")}


def bytes_increased(delta: dict) -> bool:
    return any(v > 0 for v in delta.values())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("train_log")
    p.add_argument("steps", type=int)
    p.add_argument("environment_json")
    p.add_argument("--head-before", default="")
    p.add_argument("--head-after", default="")
    p.add_argument("--worker-before", default="")
    p.add_argument("--worker-after", default="")
    p.add_argument("--head-node", default="")
    p.add_argument("--worker-node", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    log = open(a.train_log, errors="replace").read()
    environment = json.load(open(a.environment_json))
    want = a.steps
    flat = re.sub(r"\s+", " ", log)
    applied = [(int(s), int(n), int(k)) for s, n, k in re.findall(
        r"neuron_nixl applied policy step (\d+) on (\d+) TP workers; verified (\d+) replicated parameters", flat)]
    lines = {}
    for m in re.finditer(r"step:(\d+) - .*", log):
        lines[int(m.group(1))] = lines.get(int(m.group(1)), "") + m.group(0) + "\n"

    def per_step(key: str) -> list:
        found = [re.search(rf"{re.escape(key)}:{NUMBER}", lines[s]) for s in sorted(lines)]
        return [float(m.group(1)) for m in found if m]

    grad_norms = per_step("actor/grad_norm")
    tp = re.search(r"tensor_model_parallel_size:\s*(\d+)", log)
    rollout_tp = int(tp.group(1)) if tp else 2
    system = environment.get("system", {})

    head_delta = bytes_delta(a.head_before, a.head_after)
    worker_delta = bytes_delta(a.worker_before, a.worker_after)

    result = {
        "device": "neuron" if re.search(r"\bdevice: neuron\b", log) else None,
        "system": system,
        "source_revisions": environment.get("source_revisions"),
        "steps": sorted(lines),
        "grad_norm": grad_norms,
        "rewards": per_step("critic/score/mean"),
        "update_weights_seconds": [round(s, 2) for s in per_step("timing_s/update_weights")],
        "nixl_send_seconds": [round(s, 2) for s in per_step("timing_s/neuron_nixl/send")],
        "nixl_applied": [{"policy_step": s, "tp_workers": n, "verified_parameters": k} for s, n, k in applied],
        "head_node": a.head_node,
        "worker_node": a.worker_node,
        "head_efa_bytes_delta": head_delta,
        "worker_efa_bytes_delta": worker_delta,
        "checks": {
            "device_is_neuron": bool(re.search(r"\bdevice: neuron\b", log)),
            "all_steps_ran": len(lines) == want,
            "gradient_finite": len(grad_norms) == want and all(math.isfinite(g) for g in grad_norms),
            "weights_synced_over_nixl_every_step": len({s for s, _, _ in applied}) >= want
            and all(n == rollout_tp and k > 0 for _, n, k in applied),
            "trainer_and_rollout_on_different_nodes": bool(a.head_node) and bool(a.worker_node)
            and a.head_node != a.worker_node,
            "efa_bytes_moved_on_head": bytes_increased(head_delta),
            "efa_bytes_moved_on_worker": bytes_increased(worker_delta),
        },
    }
    with open(a.out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
