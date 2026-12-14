"""GSM8K reward for the smoke test: verl's own GSM8K score, with the answer taken as the last number of the response,
plus a tie-breaker of at most 0.01.

verl's default for openai/gsm8k is its strict method, which scores only answers written after "####". Qwen3-0.6B
rarely writes that marker without thinking, so every sample scored 0, the group-relative advantage was 0 and the
gradient was exactly 0. The flexible method of the same function takes the last number instead.

With two prompts of four samples, both groups can still be all right or all wrong (one verified run had one prompt
solved 4 of 4 and the other 0 of 4 in both steps), and then the gradient is again exactly 0. The tie-breaker, 0.01
times the share of digit characters in the response, differs between samples, so a group never has equal rewards. It
is smaller than the GSM8K score, so a right answer always ranks above a wrong one.
"""

from verl.experimental.reward_loop.reward_score import gsm8k


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    digits = sum(c.isdigit() for c in solution_str) / max(len(solution_str), 1)
    return gsm8k.compute_score(solution_str, ground_truth, method="flexible") + 0.01 * digits
