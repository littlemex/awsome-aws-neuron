"""Writes the result file of the miles run from the trainer's log, for ../../common/result_line.py.

miles logs one "rollout N: {...}" line per rollout, one "step N: {...}" line per training step with
'train/grad_norm', and one "perf N: {...}" line per rollout with 'perf/update_weights_time', the time of the weight
sync from the trainer into the engine. The checks ask for every rollout, a finite non-zero gradient at every step, and
one weight sync per rollout. The reward is recorded as 'rollout/raw_reward', before miles normalizes it within each
group ('rollout/rewards' averages to about 0 by construction).

  python3 miles_result.py <train log> <number of rollouts> <result.json>
"""

import json
import math
import re
import sys


def floats(key: str, text: str) -> list:
    return [float(v) for v in re.findall(rf"'{re.escape(key)}': ([-+]?(?:[0-9.]+(?:[eE][-+]?[0-9]+)?|nan|inf))", text)]


def main() -> None:
    log, want, out = open(sys.argv[1], errors="replace").read(), int(sys.argv[2]), sys.argv[3]
    rollouts = sorted({int(n) for n in re.findall(r"\brollout (\d+): \{", log)})
    steps = re.findall(r"\bstep \d+: \{", log)
    grad_norms = floats("train/grad_norm", log)
    syncs = floats("perf/update_weights_time", log)
    rewards = floats("rollout/raw_reward", log)
    result = {"rollouts": rollouts, "grad_norm": grad_norms, "update_weights_seconds": [round(s, 2) for s in syncs],
              "raw_rewards": rewards[:want],
              "checks": {"all_rollouts_ran": len(rollouts) == want,
                         "gradient_nonzero": bool(steps) and len(grad_norms) == len(steps)
                         and all(math.isfinite(g) and g > 0 for g in grad_norms),
                         "weights_synced_every_rollout": len(syncs) >= want,
                         "reward_logged_every_rollout": len(rewards) >= want}}
    with open(out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
