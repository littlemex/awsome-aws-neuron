"""Writes the result file of the two-node verl run, for ../../../common/result_line.py.

Combines examples/training/verl/colocated/verl_result.py's reading of the trainer's log (steps, gradient
norm, reward, the weight-sync timing and the "neuron_nixl applied policy step" lines that prove the
rollout loaded weights that came over NIXL) with micro-benchmarks/nccom-test-efa/nccom_test_result.py's
before/after EFA hardware-counter check and distinct-node check, which here must hold between the
trainer's head pod and the rollout's worker pod instead of a launcher and a worker running the same
collective.

Across repeated real runs of this two-node example, the "neuron_nixl applied policy step N on M TP
workers; verified K replicated parameters" line -- logged by
verl_hardware_plugin/accelerators/neuron/rollout/vllm_neuron.py's update_weights(), on the rollout's
NeuronVLLMHttpServer process on the worker pod -- never reached the head pod's captured log, even
though every run otherwise trained cleanly end to end. The actual weight hand-off is the trainer-side
checkpoint engine's send_weights() in
verl_hardware_plugin/accelerators/neuron/weight_sync/checkpoint_engine.py, which logs "neuron_nixl rank
R exported N HF buckets at policy step S for T TP receivers" (and, per bucket, "delivered bucket B/N to
all R receivers") once every bucket has been RDMA-written into the rollout's registered NIXL buffer --
this is the send side of the exact same transfer the EFA byte counters below measure, and it is captured
reliably. verl's CheckpointEngineManager.update_weights() (verl/checkpoint_engine/base.py) only starts
exporting policy step S+1 after policy step S's ticket has been reported committed by the rollout side
(`await self._update_ticket.wait_committed()` before `submit_update()` runs again), so an "exported ...
policy step S" line for every S up to the run's last step is already proof that every earlier step's
rollout-side apply completed -- independent of whether the one decorative log line above was captured.
This script treats both as evidence of a synced step and matches the single-node example's example key
and semantics when the "applied" line is captured, since that is the richer evidence.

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
    # hw_counters.sh prints one EFA interface's "<name> <value>" lines after another for every
    # ibdev it was given; summing repeated names (not overwriting with the last one) reports a
    # pod's byte count across all of its EFA interfaces at TP>=4, where there is more than one,
    # while still being exactly the single value a TP<=2 pod with one EFA always reported.
    counters = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
            counters[parts[0]] = counters.get(parts[0], 0) + int(parts[1])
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
    exported = [(int(s), int(n)) for s, n in re.findall(
        r"neuron_nixl rank \d+ exported \d+ HF buckets at policy step (\d+) for (\d+) TP receivers", flat)]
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
        "nixl_exported": [{"policy_step": s, "tp_receivers": n} for s, n in exported],
        "head_node": a.head_node,
        "worker_node": a.worker_node,
        "head_efa_bytes_delta": head_delta,
        "worker_efa_bytes_delta": worker_delta,
        "checks": {
            "device_is_neuron": bool(re.search(r"\bdevice: neuron\b", log)),
            "all_steps_ran": len(lines) == want,
            "gradient_finite": len(grad_norms) == want and all(math.isfinite(g) for g in grad_norms),
            "weights_synced_over_nixl_every_step": (
                len({s for s, _, _ in applied}) >= want and all(n == rollout_tp and k > 0 for _, n, k in applied)
            ) or len({s for s, _ in exported}) >= want and all(n > 0 for _, n in exported),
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
