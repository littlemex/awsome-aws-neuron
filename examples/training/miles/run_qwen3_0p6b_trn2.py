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
LR = os.environ.get("LR", "1e-6")

# --recipe's own CLI type is miles' Literal["smoke", "full"] (scripts/trainium/torchtitan_launch.py's ScriptArgs),
# so a learning run has to reuse the "full" name, not add a new one; _RECIPES itself is a plain dict this module
# can still overwrite. smoke: 2 rollouts of 2 prompts x 2 samples, 64 response tokens, one training batch of 4
# per rollout. full (here, a GSM8K learning run, not the upstream dapo-math/AIME one): a real GSM8K reward
# (--rm-type math, below) instead of the smoke test's digits_reward, and enough response tokens for a boxed
# answer to fit, so a run can move accuracy rather than only move the weights (Issue #37); enable_eval=False
# because this launcher's _prepare() never downloads the upstream recipe's own AIME eval data. Both recipes
# share NUM_ROLLOUT and LR, since only one of them runs at a time.
# Fields: num_rollout, rollout_batch_size, n_samples_per_prompt, max_response_len, global_batch_size.
L._RECIPES["smoke"] = L._Recipe(int(os.environ.get("NUM_ROLLOUT", "2")), 2, 2, 64, 4, enable_eval=False)
L._RECIPES["full"] = L._Recipe(int(os.environ.get("NUM_ROLLOUT", "2")), 4, 4, 256, 16, enable_eval=False)

MODEL = L.TitanNeuronModel(
    name="Qwen3-0.6B",
    titan_model_name="qwen3",
    titan_model_flavor="0.6B",
    seq_length=SEQ_LENGTH,
    num_trainer_cores=NUM_TRAINER_CORES,
    train_args="--distributed-backend neuron:neuron,cpu:gloo ",
)

# execute_train names dapo-math; flags given later win, so these point the rollout at GSM8K. The smoke recipe's
# reward is digits_reward.py, beside this file, because the GSM8K reward is 0 at the smoke recipe's 64 tokens; the
# full recipe's 256 response tokens leave room for a boxed answer, so it uses miles' own built-in "math" reward
# (grade_answer_verl against the "label" column prepare_gsm8k.py writes).
GSM8K_ARGS_SMOKE = "--prompt-data {data_dir}/gsm8k/train.parquet --input-key messages --custom-rm-path digits_reward.reward "
GSM8K_ARGS_LEARN = "--prompt-data {data_dir}/gsm8k/train.parquet --input-key messages --rm-type math "

app = typer.Typer()


def _prepare(args: L.ScriptArgs) -> None:
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.model_dir} {args.data_dir}")
    U.exec_command_cpu(f"hf download Qwen/{MODEL.name} --revision {MODEL_REVISION} --local-dir {args.model_dir}/{MODEL.name}")
    # built from openai/gsm8k (MIT) by prepare_gsm8k.py, beside this file
    U.exec_command_cpu(f"python3 {Path(__file__).parent / 'prepare_gsm8k.py'} --out-dir {args.data_dir}/gsm8k")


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
    gsm8k_args = GSM8K_ARGS_LEARN if args.recipe == "full" else GSM8K_ARGS_SMOKE
    # GSM8K_ARGS*'s own flags already win over execute_train's defaults by coming later; --lr here wins over
    # GSM8K_ARGS* the same way, since args.extra_args is appended last of all.
    args.extra_args = gsm8k_args.format(data_dir=args.data_dir) + f"--lr {LR} " + args.extra_args
    L.execute_train(args, MODEL, launcher_file=__file__)


@app.callback()
def _callback() -> None:
    pass


if __name__ == "__main__":
    app()
