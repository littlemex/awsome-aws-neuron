"""Writes the result file of the AReaL run from the trainer's log, for ../../common/result_line.py.

AReaL prints "Train step N/M done" after each step, followed by a table with one "name │ value" row per metric:
'ppo_actor/update/grad_norm', 'timeperf/update_weights' (the time of the weight update into the rollout server) and
'ppo_actor/task_reward/avg'. The checks ask for every step, a finite gradient norm at every step, a non-zero one at
least once (a step whose groups all got equal rewards has no advantage, so a zero there is correct).

The Neuron patch makes the rollout engine log "Neuron weight update: copied N tensors (M left on meta), K changed in
the served model" each time it copies new weights into the model it serves, after reading every copied tensor back;
the engine checks ask for at least as many such updates as steps (the engine may also load weights before the first
step), each copying the same number of tensors, and for at least one update that changed a tensor of the served
model. The trainer's device type, written by setup.sh to /work/trainer.device, must be neuron. The NeuronCores the
device plugin gave each side and the ones each side ran on, written by trainer.sh to /work/cores.json, are recorded.

  python3 areal_result.py <train log> <rollout log> <number of steps> <result.json>
"""

import json
import math
import os
import re
import sys

NUMBER = r"([-+]?(?:[0-9.]+(?:[eE][-+]?[0-9]+)?|nan|inf))"


def floats(key: str, text: str) -> list:
    return [float(v) for v in re.findall(rf"{re.escape(key)}\s*│\s*{NUMBER}", text)]


def main() -> None:
    log, engine_log = (open(f, errors="replace").read() for f in sys.argv[1:3])
    want, out = int(sys.argv[3]), sys.argv[4]
    # The engine's log handler may wrap long lines, so whitespace is collapsed before matching.
    updates = [tuple(int(x) for x in m) for m in re.findall(
        r"Neuron weight update: copied (\d+) tensors \((\d+) left on meta\), (\d+) changed",
        re.sub(r"\s+", " ", engine_log))]
    steps = sorted({int(n) for n in re.findall(r"Train step (\d+)/\d+ done", log)})
    grad_norms = floats("ppo_actor/update/grad_norm", log)
    syncs = floats("timeperf/update_weights", log)
    rewards = floats("ppo_actor/task_reward/avg", log)
    cores = json.load(open("/work/cores.json")) if os.path.exists("/work/cores.json") else None
    if cores:
        first = lambda s: s.split(",")[0].split("-")[0]
        cores["rollout_core_in_allocation"] = "0" in (first(cores["given_to_trainer"]), first(cores["given_to_rollout"]))
    device = open("/work/trainer.device").read().strip() if os.path.exists("/work/trainer.device") else None
    result = {"device": device, "cores": cores, "steps": steps, "grad_norm": grad_norms, "update_weights_seconds": [round(s, 2) for s in syncs],
              "rewards": rewards,
              "engine_updates": [{"copied": c, "left_on_meta": m, "changed": k} for c, m, k in updates],
              "checks": {"device_is_neuron": device == "neuron",
                         "all_steps_ran": len(steps) == want,
                         "gradient_finite": len(grad_norms) == want and all(math.isfinite(g) for g in grad_norms),
                         "gradient_nonzero_once": any(math.isfinite(g) and g > 0 for g in grad_norms),
                         "engine_loaded_every_step": len(updates) >= want and len({c for c, _, _ in updates}) == 1
                         and all(c > 0 for c, _, _ in updates),
                         "engine_weights_changed": any(k > 0 for _, _, k in updates)}}
    with open(out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
