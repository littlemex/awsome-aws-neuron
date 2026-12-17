"""Qwen3-0.6B GRPO on one trn2.3xlarge with miles: torchtitan trainer + sglang-neuron rollout.

A trn2.3xlarge has one Trainium2 device with 8 physical NeuronCores, 4 logical cores at LNC 2. The trainer runs FSDP
on logical cores 0-1 and one sglang-neuron engine serves the policy with TP 2 on cores 2-3. Everything else is miles'
scripts/trainium/torchtitan_launch.py, which this launcher reuses unchanged: the module reads ENGINE_TP_SIZE and
_RECIPES when its functions run, so setting them here is enough.

Run inside the miles Neuron image (miles' docker/Dockerfile.neuron) with PYTHONPATH=/root/miles:
  python /opt/launch/run_qwen3_0p6b_trn2.py prepare
  python /opt/launch/run_qwen3_0p6b_trn2.py sglang --engine-first-core 2     # stays in the foreground
  python /opt/launch/run_qwen3_0p6b_trn2.py train --engine-first-core 2 --recipe smoke
"""

import os
from pathlib import Path

import typer
from scripts.trainium import torchtitan_launch as L

from miles.utils.external_utils import command_utils

L.ENGINE_TP_SIZE = int(os.environ.get("ENGINE_TP_SIZE", "2"))
NUM_TRAINER_CORES = int(os.environ.get("NUM_TRAINER_CORES", "2"))
SEQ_LENGTH = int(os.environ.get("SEQ_LENGTH", "2048"))
MODEL_REVISION = os.environ.get("MODEL_REVISION", "c1899de289a04d12100db370d81485cdf75e47ca")

# smoke: 2 rollouts of 2 prompts x 2 samples, 64 response tokens, one training batch of 4 per rollout.
# Fields: num_rollout, rollout_batch_size, n_samples_per_prompt, max_response_len, global_batch_size.
L._RECIPES["smoke"] = L._Recipe(int(os.environ.get("NUM_ROLLOUT", "2")), int(os.environ.get("ROLLOUT_BATCH", "2")),
                                int(os.environ.get("N_SAMPLES", "2")), int(os.environ.get("MAX_RESPONSE_LEN", "64")),
                                int(os.environ.get("GLOBAL_BATCH", "4")),
                                enable_eval=os.environ.get("ENABLE_EVAL", "0") == "1")

MODEL = L.TitanNeuronModel(
    name="Qwen3-0.6B",
    titan_model_name="qwen3",
    titan_model_flavor="0.6B",
    seq_length=SEQ_LENGTH,
    num_trainer_cores=NUM_TRAINER_CORES,
    train_args="--distributed-backend neuron:neuron,cpu:gloo ",
)

# execute_train names dapo-math; flags given later win, so these point the rollout at GSM8K. The reward is the
# smoke-test reward of digits_reward.py, beside this file, because the GSM8K reward is 0 at 64 tokens.
GSM8K_ARGS = "--prompt-data {data_dir}/gsm8k/train.parquet --input-key messages "
# Experiment: MILES_REWARD=gsm8k keeps the launcher's --rm-type math (the last \boxed{} against the label);
# the default stays the digits reward. MILES_EVAL_N>0 adds a greedy eval on the first N GSM8K test rows before
# training and after the last rollout.
if os.environ.get("MILES_REWARD", "digits") == "digits":
    GSM8K_ARGS += "--custom-rm-path digits_reward.reward "
if os.environ.get("MILES_LR"):
    GSM8K_ARGS += f"--lr {os.environ['MILES_LR']} "
EVAL_N = int(os.environ.get("MILES_EVAL_N", "0"))
if EVAL_N:
    GSM8K_ARGS += (f"--eval-interval {os.environ.get('NUM_ROLLOUT', '2')} "
                   "--eval-prompt-data gsm8k {data_dir}/gsm8k/test_head.parquet --n-samples-per-eval-prompt 1 "
                   f"--eval-max-response-len {os.environ.get('MAX_RESPONSE_LEN', '64')} --eval-temperature 0 --eval-top-p 1 ")

app = typer.Typer()


def _prepare(args: L.ScriptArgs) -> None:
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.model_dir} {args.data_dir}")
    U.exec_command_cpu(f"hf download Qwen/{MODEL.name} --revision {MODEL_REVISION} --local-dir {args.model_dir}/{MODEL.name}")
    # built from openai/gsm8k (MIT) by prepare_gsm8k.py, beside this file
    U.exec_command_cpu(f"python3 {Path(__file__).parent / 'prepare_gsm8k.py'} --out-dir {args.data_dir}/gsm8k")
    if EVAL_N:
        U.exec_command_cpu(f"python3 -c \"import pandas as pd; pd.read_parquet('{args.data_dir}/gsm8k/test.parquet').head({EVAL_N}).to_parquet('{args.data_dir}/gsm8k/test_head.parquet', index=False)\"")


@app.command()
@command_utils.dataclass_cli
def prepare(args: L.ScriptArgs):
    """Download Qwen3-0.6B and build GSM8K from openai/gsm8k."""
    _prepare(args)


@app.command()
@command_utils.dataclass_cli
def sglang(args: L.ScriptArgs):
    """Serve the policy with TP ENGINE_TP_SIZE from --engine-first-core, in the foreground."""
    L.serve_sglang(args, MODEL)


@app.command()
@command_utils.dataclass_cli
def train(args: L.ScriptArgs):
    """Train on cores 0..NUM_TRAINER_CORES-1 against the sglang server."""
    _prepare(args)
    args.extra_args = GSM8K_ARGS.format(data_dir=args.data_dir) + args.extra_args
    L.execute_train(args, MODEL, launcher_file=__file__)


@app.callback()
def _callback() -> None:
    pass


if __name__ == "__main__":
    app()
