"""Smoke-test reward for miles: the share of digit characters in the response.

miles' GSM8K reward is 0 for every sample at 64 response tokens, so the group-relative advantage is 0 and the policy
gradient is exactly 0. This reward differs between the samples of a group from the first tokens, as `--reward digits`
does in the grpo-pytorch and grpo-trl examples, so a training step moves the weights. The launcher passes it to miles
with --custom-rm-path digits_reward.reward; miles calls it with its arguments and one sample.
"""


async def reward(args, sample, **kwargs) -> float:
    text = sample.response or ""
    return sum(c.isdigit() for c in text) / max(len(text), 1)
