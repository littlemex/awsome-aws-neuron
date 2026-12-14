"""AReaL GRPO on GSM8K with the RLVR workflow, which works in SPMD mode (no proxy workers).

Written for this example on AReaL's public API (PPOTrainer, RLVRWorkflow, the GSM8K dataset and reward).
"""
import functools
import sys

import areal.dataset.gsm8k
from areal import PPOTrainer
from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.dataset import get_custom_dataset
from areal.utils.hf_utils import load_hf_tokenizer

# AReaL loads openai/gsm8k without a revision; pin it by passing one to every load.
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
areal.dataset.gsm8k.load_dataset = functools.partial(areal.dataset.gsm8k.load_dataset, revision=GSM8K_REVISION)


def main(args):
    config, _ = load_expr_config(args, GRPOConfig)
    tokenizer = load_hf_tokenizer(config.tokenizer_path)
    train_dataset = get_custom_dataset(split="train", dataset_config=config.train_dataset, tokenizer=tokenizer)
    workflow_kwargs = dict(
        reward_fn="areal.reward.gsm8k.gsm8k_reward_fn",
        gconfig=config.gconfig,
        tokenizer=config.tokenizer_path,
        enable_thinking=False,
    )
    with PPOTrainer(config, train_dataset=train_dataset, valid_dataset=None) as trainer:
        trainer.train(workflow="areal.workflow.rlvr.RLVRWorkflow", workflow_kwargs=workflow_kwargs)


if __name__ == "__main__":
    main(sys.argv[1:])
