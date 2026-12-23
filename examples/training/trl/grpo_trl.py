"""TRL GRPOTrainer on the native `neuron` device with transformers generation (no vLLM).

  python grpo_trl.py --model /work/model --data /work/gsm8k/train.parquet --steps 2

With --push-url (or RL_PUSHGATEWAY_URL), every logged step is pushed to a Pushgateway as rl_* gauges.
"""

import argparse
import json
import math
import os
import re
import urllib.request

import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

# TRL log keys shown on the RL dashboard, under the names the other examples use.
PUSHED = {"reward": "reward_mean", "loss": "loss", "grad_norm": "grad_norm", "kl": "kl",
          "completions/mean_length": "completion_length"}


class RecordSteps(TrainerCallback):
    """Keeps every logged training step for the result file."""

    def __init__(self):
        self.steps = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "grad_norm" in logs:
            self.steps.append({"step": state.global_step, **{k: logs[k] for k in ("loss", "grad_norm", "reward") if k in logs}})


class PushMetrics(TrainerCallback):
    """Replaces the Pushgateway group job=rl,run=<run> with the step's metrics at every log."""

    def __init__(self, url: str, run: str):
        self.url, self.run = url, run

    def on_log(self, args, state, control, logs=None, **kwargs):
        values = {"step": state.global_step, **{name: logs[key] for key, name in PUSHED.items() if key in (logs or {})}}
        body = "".join(f"# TYPE rl_{k} gauge\nrl_{k}{{step=\"{state.global_step}\"}} {v}\n" for k, v in values.items())
        req = urllib.request.Request(f"{self.url}/metrics/job/rl/run/{self.run}", data=body.encode(), method="PUT")
        urllib.request.urlopen(req, timeout=10)


def boxed_reward(completions, label, **_):
    out = []
    for c, l in zip(completions, label):
        text = c[0]["content"] if isinstance(c, list) else c
        found = re.findall(r"\\boxed\{([^}]*)\}", text)
        out.append(1.0 if found and found[-1].replace(",", "").strip() == l.replace(",", "").strip() else 0.0)
    return out


def digits_reward(completions, **_):
    """Smoke-test reward: share of digit characters, which differs between samples after a few tokens."""
    texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
    return [sum(ch.isdigit() for ch in t) / max(len(t), 1) for t in texts]


def boxed_correct(text: str, label: str) -> bool:
    found = re.findall(r"\\boxed\{([^}]*)\}", text)
    return bool(found) and found[-1].replace(",", "").strip() == label.replace(",", "").strip()


def evaluate_gsm8k(trainer, tokenizer, eval_rows, max_new_tokens: int, max_prompt_len: int) -> int:
    """Greedy accuracy on a fixed set of {messages, label} rows, with the same chat template kwargs training's
    prompts are pre-rendered with (enable_thinking=False; see main()'s render_tokenizer), so training and
    evaluation never see a different prompt format for the same model.

    Every call pads to the same (max_prompt_len, max_new_tokens) shape, left-padding the prompt, so Neuron
    compiles the generation graph once and reuses it for every row instead of once per distinct prompt length."""
    model = trainer.model
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    correct = 0
    with torch.no_grad():
        for i, (messages, label) in enumerate(eval_rows):
            prompt = tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
            inputs = tokenizer(prompt, return_tensors="pt", padding="max_length", truncation=True,
                               max_length=max_prompt_len).to(model.device)
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tokenizer.pad_token_id)
            text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            correct += boxed_correct(text, label)
            if (i + 1) % 10 == 0:
                print(f"[INFO] eval {i + 1}/{len(eval_rows)}: {correct} correct so far", flush=True)
    model.train()
    return correct


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--out", default="/tmp/trl-out")
    p.add_argument("--reward", choices=["gsm8k", "digits"], default="gsm8k")
    p.add_argument("--group", type=int, default=2, help="generations per prompt")
    p.add_argument("--lr", type=float, default=1e-6, help="learning rate")
    p.add_argument("--max-completion-len", type=int, default=32, help="training completion length")
    p.add_argument("--eval-data", default="", help="parquet of {messages, label} rows for a before/after GSM8K check")
    p.add_argument("--eval-n", type=int, default=100, help="rows of --eval-data to use, from the start")
    p.add_argument("--eval-max-new", type=int, default=256, help="generation length for the evaluation")
    p.add_argument("--eval-max-prompt-len", type=int, default=256,
                   help="padded prompt length for the evaluation, so every call compiles the same Neuron graph")
    p.add_argument("--train-rows", type=int, default=8,
                   help="rows of --data to train on, from the start; the smoke test's default of 8 keeps a single "
                        "run under a minute, but a learning run (Issue #37) needs many distinct questions - a group "
                        "of --group identical rows every step otherwise gives the same few answers over and over, "
                        "which is not a GSM8K learning signal")
    p.add_argument("--push-url", default=os.environ.get("RL_PUSHGATEWAY_URL", ""))
    p.add_argument("--run", default=os.environ.get("RL_RUN", "grpo-trl"))
    p.add_argument("--result-file", default=os.environ.get("RL_RESULT_FILE", ""),
                   help="when set, the device, the per-step metrics and the pass checks are written there as JSON")
    a = p.parse_args()

    df = pd.read_parquet(a.data).head(a.train_rows)
    # GRPOTrainer applies the tokenizer's chat template itself only when "prompt" is still a list of messages; a
    # pre-rendered string is used as is. Qwen3's template leaves thinking on unless enable_thinking=False is given
    # (that kwarg inserts an already-closed <think></think>), and a thinking response often runs out of
    # --max-completion-len before an answer, so every reward is 0 - miles' own launcher disables it for the same
    # reason (scripts/trainium/torchtitan_launch.py's --apply-chat-template-kwargs). Pre-rendering with it here,
    # the same way evaluate_gsm8k does, keeps training and evaluation on the one prompt format either way.
    render_tokenizer = AutoTokenizer.from_pretrained(a.model)
    prompts = [render_tokenizer.apply_chat_template(list(m), tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False) for m in df["messages"]]
    ds = Dataset.from_dict({"prompt": prompts, "label": list(df["label"])})
    # TRL loads a model given by path with device_map="auto" on any non-CPU device, which spreads it over every
    # visible NeuronCore (4 on a trn2.3xlarge); device_map=None keeps the whole model on the trainer's device.
    cfg = GRPOConfig(output_dir=a.out, max_steps=a.steps, per_device_train_batch_size=a.group, num_generations=a.group,
                     max_completion_length=a.max_completion_len, learning_rate=a.lr, logging_steps=1, report_to=[],
                     bf16=True, use_vllm=False, save_strategy="no", dataloader_num_workers=0,
                     model_init_kwargs={"device_map": None},
                     # forces every rollout's completions to the same length as --max-completion-len regardless
                     # of EOS, the same fixed-shape trick evaluate_gsm8k uses, so Neuron compiles the generation
                     # graph on step 1 and reuses it; without this, a completion that stops early changes the
                     # shape and every step recompiles (337-433 s/step observed at --max-completion-len 256,
                     # instead of one compile then ~5 s/step as the smoke test's fixed 32-token completions show)
                     generation_kwargs={"min_new_tokens": a.max_completion_len})
    record = RecordSteps()
    callbacks = [record] + ([PushMetrics(a.push_url, a.run)] if a.push_url else [])
    trainer = GRPOTrainer(model=a.model, reward_funcs=digits_reward if a.reward == "digits" else boxed_reward, args=cfg, train_dataset=ds, callbacks=callbacks)
    print("[INFO] trainer device:", trainer.accelerator.device, "model device:", next(trainer.model.parameters()).device,
          flush=True)

    eval_rows = []
    if a.eval_data:
        edf = pd.read_parquet(a.eval_data).head(a.eval_n)
        eval_rows = list(zip(edf["messages"], edf["label"]))

    before = next(trainer.model.parameters()).detach().float().cpu().clone()
    tokenizer = getattr(trainer, "processing_class", None) or trainer.tokenizer
    eval_before = evaluate_gsm8k(trainer, tokenizer, eval_rows, a.eval_max_new, a.eval_max_prompt_len) if eval_rows else None
    if eval_rows:
        print(f"[INFO] GSM8K before training: {eval_before}/{len(eval_rows)}", flush=True)
    trainer.train()
    eval_after = evaluate_gsm8k(trainer, tokenizer, eval_rows, a.eval_max_new, a.eval_max_prompt_len) if eval_rows else None
    if eval_rows:
        print(f"[INFO] GSM8K after training: {eval_after}/{len(eval_rows)}", flush=True)
    moved = (next(trainer.model.parameters()).detach().float().cpu() - before).abs().max().item()
    if a.result_file:
        device = str(next(trainer.model.parameters()).device)
        checks = {"device_is_neuron": device.startswith("neuron"),
                  "all_steps_ran": len(record.steps) == a.steps,
                  "gradient_nonzero": all(math.isfinite(float(s["grad_norm"])) and float(s["grad_norm"]) > 0
                                          for s in record.steps),
                  "weights_moved": moved > 0}
        out = {"device": device, "steps": record.steps, "max_param_change": moved, "checks": checks,
               "learning_rate": a.lr, "max_completion_length": a.max_completion_len}
        if eval_rows:
            out["eval"] = {"n": len(eval_rows), "correct_before": eval_before, "correct_after": eval_after,
                           "max_new_tokens": a.eval_max_new}
        with open(a.result_file, "w") as f:
            json.dump(out, f)
    print("[DONE] TRL GRPOTrainer finished", a.steps, "steps on", next(trainer.model.parameters()).device)


if __name__ == "__main__":
    main()
