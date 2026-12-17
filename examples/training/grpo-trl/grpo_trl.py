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
from transformers import TrainerCallback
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


EVAL_PROMPT_LEN = 320


def evaluate(trainer, a, tag: str) -> dict:
    """Greedy accuracy on the first a.eval_n rows of a.eval_data, one prompt at a time with a fixed-length cache."""
    tok, model = trainer.processing_class, trainer.model
    df = pd.read_parquet(a.eval_data).head(a.eval_n)
    model.eval()
    right, answers = 0, []
    with torch.no_grad():
        for msgs, label in zip(df["messages"], df["label"]):
            prompt = tok.apply_chat_template(list(msgs), add_generation_prompt=True, enable_thinking=False, tokenize=False)
            # One padded prompt length, so the device compiles one prefill and one decode graph instead of one per
            # prompt length.
            enc = tok(prompt, return_tensors="pt", padding="max_length", max_length=EVAL_PROMPT_LEN,
                      padding_side="left", truncation=True)
            ids, mask = enc.input_ids.to(model.device), enc.attention_mask.to(model.device)
            out = model.generate(ids, attention_mask=mask, max_new_tokens=a.max_completion, do_sample=False,
                                 cache_implementation="static", pad_token_id=tok.pad_token_id)
            text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            ok = boxed_reward([text], [label])[0] == 1.0
            right += ok
            answers.append(ok)
            # The full answer, so before/after answers can be compared item by item from the pod log.
            print("[EVAL_TEXT] " + json.dumps({"tag": tag, "i": len(answers) - 1, "ok": bool(ok),
                                               "n_tokens": int(out.shape[1] - ids.shape[1]), "text": text}), flush=True)
            if len(answers) % 10 == 0:
                print(f"[EVAL] {len(answers)}/{len(df)}, {right} correct so far", flush=True)
    model.train()
    return {"n": len(df), "correct": int(right), "accuracy": right / max(len(df), 1), "per_item": answers}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--out", default="/tmp/trl-out")
    p.add_argument("--reward", choices=["gsm8k", "digits"], default="gsm8k")
    p.add_argument("--group", type=int, default=2, help="generations per prompt")
    p.add_argument("--push-url", default=os.environ.get("RL_PUSHGATEWAY_URL", ""))
    p.add_argument("--run", default=os.environ.get("RL_RUN", "grpo-trl"))
    p.add_argument("--result-file", default=os.environ.get("RL_RESULT_FILE", ""),
                   help="when set, the device, the per-step metrics and the pass checks are written there as JSON")
    p.add_argument("--train-rows", type=int, default=8, help="training prompts taken from the head of --data")
    p.add_argument("--max-completion", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--eval-data", default="", help="when set, greedy accuracy on its first --eval-n rows before and after")
    p.add_argument("--eval-n", type=int, default=100)
    a = p.parse_args()

    df = pd.read_parquet(a.data).head(a.train_rows)
    ds = Dataset.from_dict({"prompt": [list(m) for m in df["messages"]], "label": list(df["label"])})
    # TRL loads a model given by path with device_map="auto" on any non-CPU device, which spreads it over every
    # visible NeuronCore (4 on a trn2.3xlarge); device_map=None keeps the whole model on the trainer's device.
    cfg = GRPOConfig(output_dir=a.out, max_steps=a.steps, per_device_train_batch_size=a.group, num_generations=a.group,
                     max_completion_length=a.max_completion, learning_rate=a.lr, logging_steps=1, report_to=[],
                     bf16=True, use_vllm=False, save_strategy="no", dataloader_num_workers=0,
                     model_init_kwargs={"device_map": None},
                     # Same prompt as evaluate(): without this TRL applies Qwen3's default template (thinking on),
                     # so training and the greedy evaluation would see different prompts.
                     chat_template_kwargs={"enable_thinking": False})
    record = RecordSteps()
    callbacks = [record] + ([PushMetrics(a.push_url, a.run)] if a.push_url else [])
    trainer = GRPOTrainer(model=a.model, reward_funcs=digits_reward if a.reward == "digits" else boxed_reward, args=cfg, train_dataset=ds, callbacks=callbacks)
    print("[INFO] trainer device:", trainer.accelerator.device, "model device:", next(trainer.model.parameters()).device,
          flush=True)
    before = next(trainer.model.parameters()).detach().float().cpu().clone()
    acc_before = evaluate(trainer, a, "before") if a.eval_data else None
    trainer.train()
    acc_after = evaluate(trainer, a, "after") if a.eval_data else None
    print("[EVAL]", json.dumps({"before": acc_before, "after": acc_after}), flush=True)
    moved = (next(trainer.model.parameters()).detach().float().cpu() - before).abs().max().item()
    if a.result_file:
        device = str(next(trainer.model.parameters()).device)
        checks = {"device_is_neuron": device.startswith("neuron"),
                  "all_steps_ran": len(record.steps) == a.steps,
                  "gradient_nonzero": all(math.isfinite(float(s["grad_norm"])) and float(s["grad_norm"]) > 0
                                          for s in record.steps),
                  "weights_moved": moved > 0}
        with open(a.result_file, "w") as f:
            json.dump({"device": device, "eval_before": acc_before, "eval_after": acc_after, "steps": record.steps, "max_param_change": moved, "checks": checks}, f)
    print("[DONE] TRL GRPOTrainer finished", a.steps, "steps on", next(trainer.model.parameters()).device)


if __name__ == "__main__":
    main()
