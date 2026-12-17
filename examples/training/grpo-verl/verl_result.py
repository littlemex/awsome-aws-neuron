"""Writes the result file of the verl run from its log, for ../../common/result_line.py.

verl's console logger prints one "step:N - key:value - ..." line per step, with 'actor/grad_norm', 'critic/score/mean'
(the mean GSM8K reward of the step) and 'timing_s/update_weights' (the time of the weight sync into the vLLM Neuron
server). The checks ask for every step and a finite gradient norm at every step.

The weight sync is the plugin's neuron_nixl checkpoint engine. After every sync each rollout server logs
"neuron_nixl applied policy step S on N TP workers; verified K replicated parameters": the new weights arrived over
NIXL in the rollout's HBM, were loaded into the model the server runs, and the parameters that every TP worker holds
whole read back with the trainer's checksums. The engine checks ask for one such line for every step, on every TP
worker of the rollout, with at least one verified parameter.

  python3 verl_result.py <train log> <number of steps> <environment.json> <result.json>

<environment.json> is the output of the plugin's check_neuron_environment.py: the installed versions and the node's
Neuron driver, libfabric and runtime versions, which the result records.
"""

import json
import math
import re
import sys

NUMBER = r"([-+]?(?:[0-9.]+(?:[eE][-+]?[0-9]+)?|nan|inf))"


def main() -> None:
    log, want = open(sys.argv[1], errors="replace").read(), int(sys.argv[2])
    environment, out = json.load(open(sys.argv[3])), sys.argv[4]
    flat = re.sub(r"\s+", " ", log)
    applied = [(int(s), int(n), int(k)) for s, n, k in re.findall(
        r"neuron_nixl applied policy step (\d+) on (\d+) TP workers; verified (\d+) replicated parameters", flat)]
    lines = {}
    val = {}
    for m in re.finditer(r"step:(\d+) - .*", log):
        for k, x in re.findall(r"(val-core/[^:]+):(?:np\.float64\()?" + NUMBER, m.group(0)):
            val.setdefault(k, []).append((int(m.group(1)), float(x)))
        if "training/global_step" not in m.group(0) and "actor/grad_norm" not in m.group(0):
            continue
        lines[int(m.group(1))] = lines.get(int(m.group(1)), "") + m.group(0) + "\n"

    def per_step(key: str) -> list:
        found = [re.search(rf"{re.escape(key)}:{NUMBER}", lines[s]) for s in sorted(lines)]
        return [float(m.group(1)) for m in found if m]

    grad_norms = per_step("actor/grad_norm")
    tp = re.search(r"tensor_model_parallel_size:\s*(\d+)", log)
    rollout_tp = int(tp.group(1)) if tp else 2
    system = environment.get("system", {})
    result = {
        "device": "neuron" if re.search(r"\bdevice: neuron\b", log) else None,
        "system": system,
        "source_revisions": environment.get("source_revisions"),
        "steps": sorted(lines),
        "grad_norm": grad_norms,
        "rewards": per_step("critic/score/mean"),
        "validation": val,
        "update_weights_seconds": [round(s, 2) for s in per_step("timing_s/update_weights")],
        "nixl_send_seconds": [round(s, 2) for s in per_step("timing_s/neuron_nixl/send")],
        "nixl_applied": [{"policy_step": s, "tp_workers": n, "verified_parameters": k} for s, n, k in applied],
        "checks": {
            "device_is_neuron": bool(re.search(r"\bdevice: neuron\b", log)),
            "all_steps_ran": len(lines) == want,
            "gradient_finite": len(grad_norms) == want and all(math.isfinite(g) for g in grad_norms),
            "weights_synced_over_nixl_every_step": len({s for s, _, _ in applied}) >= want
            and all(n == rollout_tp and k > 0 for _, n, k in applied),
        },
    }
    with open(out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
