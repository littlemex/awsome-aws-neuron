"""GSM8K reward for the smoke test: verl's own GSM8K score, with the answer taken as the last number of the response.

verl's default for openai/gsm8k is its strict method, which scores only answers written after "####". Qwen3-0.6B
rarely writes that marker without thinking, so every sample scored 0, the group-relative advantage was 0 and the
gradient was exactly 0. The flexible method of the same function takes the last number instead.
"""

from verl.experimental.reward_loop.reward_score import gsm8k


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return gsm8k.compute_score(solution_str, ground_truth, method="flexible")
