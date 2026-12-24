"""Writes the result file of the miles run from the trainer's log, for ../../common/result_line.py.

miles logs one "rollout N: {...}" line per rollout, one "step N: {...}" line per training step with
'train/grad_norm', and one "perf N: {...}" line per rollout with 'perf/update_weights_time', the time of the weight
sync from the trainer into the engine. The checks ask for every rollout, a finite non-zero gradient at every step, and
one weight sync per rollout. The reward is recorded as 'rollout/raw_reward', before miles normalizes it within each
group ('rollout/rewards' averages to about 0 by construction).

With the two gsm8k_eval.py result files (empty string for either when EVAL_N=0), also records the GSM8K accuracy
before and after training and checks "engine_weights_changed": that the engine's greedy response to a fixed prompt
differed after the weight sync, which asks the engine for its live weights rather than trusting a logged line
(Issue #26).

  python3 miles_result.py <train log> <number of rollouts> <result.json> [eval_before.json] [eval_after.json]
"""

import json
import math
import re
import sys


def floats(key: str, text: str) -> list:
    return [float(v) for v in re.findall(rf"'{re.escape(key)}': ([-+]?(?:[0-9.]+(?:[eE][-+]?[0-9]+)?|nan|inf))", text)]


def load(path: str):
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def main() -> None:
    log, want, out = open(sys.argv[1], errors="replace").read(), int(sys.argv[2]), sys.argv[3]
    eval_before = load(sys.argv[4]) if len(sys.argv) > 4 else None
    eval_after = load(sys.argv[5]) if len(sys.argv) > 5 else None
    rollouts = sorted({int(n) for n in re.findall(r"\brollout (\d+): \{", log)})
    steps = re.findall(r"\bstep \d+: \{", log)
    grad_norms = floats("train/grad_norm", log)
    syncs = floats("perf/update_weights_time", log)
    rewards = floats("rollout/raw_reward", log)
    checks = {"all_rollouts_ran": len(rollouts) == want,
              "gradient_nonzero": bool(steps) and len(grad_norms) == len(steps)
              and all(math.isfinite(g) and g > 0 for g in grad_norms),
              "weights_synced_every_rollout": len(syncs) >= want,
              "reward_logged_every_rollout": len(rewards) >= want}
    result = {"rollouts": rollouts, "grad_norm": grad_norms, "update_weights_seconds": [round(s, 2) for s in syncs],
              "raw_rewards": rewards[:want]}
    if eval_before and eval_after:
        checks["engine_weights_changed"] = eval_before["fixed_prompt_response"] != eval_after["fixed_prompt_response"]
        result["eval"] = {"n": eval_before["n"], "correct_before": eval_before["correct"],
                          "correct_after": eval_after["correct"]}
    result["checks"] = checks
    with open(out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
