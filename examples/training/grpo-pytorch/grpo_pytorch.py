"""Minimal GRPO in plain PyTorch + transformers on the native `neuron` device: no RL library, no serving engine.

Generation is transformers' generate and training is a plain backward + AdamW, both on device "neuron".
It checks that both halves of an RL step run on Trainium; it is not tuned for speed.

  python grpo_pytorch.py --model /work/model --data /work/gsm8k/train.parquet --steps 2 --group 4

The first step compiles every graph (about 12 minutes for Qwen3-0.6B on trn2.3xlarge); later steps reuse them.
"""

import argparse
import json
import math
import os
import re
import time
import urllib.request

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def reward(text: str, label: str) -> float:
    found = re.findall(r"\\boxed\{([^}]*)\}", text)
    return 1.0 if found and found[-1].replace(",", "").strip() == label.replace(",", "").strip() else 0.0


def push(url: str, run: str, step: int, values: dict) -> None:
    """Replaces the Pushgateway group job=rl,run=<run> with one gauge per value, labelled with the step."""
    body = "".join(f"# TYPE rl_{k} gauge\nrl_{k}{{step=\"{step}\"}} {v}\n" for k, v in values.items())
    req = urllib.request.Request(f"{url}/metrics/job/rl/run/{run}", data=body.encode(), method="PUT")
    urllib.request.urlopen(req, timeout=10)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--prompts", type=int, default=1)
    p.add_argument("--group", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--push-url", default=os.environ.get("RL_PUSHGATEWAY_URL", ""),
                   help="Pushgateway base URL; when set, each step's metrics are pushed as rl_* gauges")
    p.add_argument("--reward", choices=["gsm8k", "digits"], default="gsm8k",
                   help="digits: share of digit characters in the completion, a smoke-test reward that differs between "
                        "samples so the advantage, and therefore the gradient, is not zero after a few tokens")
    p.add_argument("--run", default=os.environ.get("RL_RUN", "grpo-pytorch"))
    p.add_argument("--result-file", default=os.environ.get("RL_RESULT_FILE", ""),
                   help="when set, the device, the per-step metrics and the pass checks are written there as JSON")
    a = p.parse_args()

    dev = torch.device("neuron")
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
    df = pd.read_parquet(a.data)
    steps = []

    for step in range(a.steps):
        rows = df.sample(a.prompts, random_state=step)
        prompts = [tok.apply_chat_template(list(m), tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for m in rows["messages"]]
        batch = tok([q for q in prompts for _ in range(a.group)], return_tensors="pt", padding=True).to(dev)
        t0 = time.time()
        model.eval()
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=a.max_new_tokens, do_sample=True, temperature=1.0,
                                 pad_token_id=tok.pad_token_id)
        t_gen = time.time() - t0
        comp = out[:, batch["input_ids"].shape[1]:]
        texts = tok.batch_decode(comp, skip_special_tokens=True)
        labels = [l for l in rows["label"] for _ in range(a.group)]
        score = (lambda t, l: sum(c.isdigit() for c in t) / max(len(t), 1)) if a.reward == "digits" else reward
        r = torch.tensor([score(t, l) for t, l in zip(texts, labels)]).view(a.prompts, a.group)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1).to(dev)

        t1 = time.time()
        model.train()
        mask = (comp != tok.pad_token_id).to(torch.bfloat16)
        logits = model(input_ids=out, attention_mask=(out != tok.pad_token_id).long()).logits
        logits = logits[:, batch["input_ids"].shape[1] - 1:-1].float()
        logp = torch.log_softmax(logits, -1).gather(-1, comp.unsqueeze(-1)).squeeze(-1)
        loss = -((logp * mask).sum(1) / mask.sum(1).clamp(min=1) * adv).mean()
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = next(model.parameters()).detach().float().cpu().clone()
        opt.step()
        moved = (next(model.parameters()).detach().float().cpu() - before).abs().max().item()
        t_train = time.time() - t1
        print(f"[step {step}] reward_mean={r.mean().item():.3f} loss={loss.item():.5f} grad_norm={gn.item():.4f} max_param_change={moved:.3e} "
              f"gen={t_gen:.1f}s train={t_train:.1f}s sample={texts[0][:80]!r}", flush=True)
        steps.append({"step": step, "reward_mean": round(r.mean().item(), 4), "loss": loss.item(), "grad_norm": gn.item(),
                      "max_param_change": moved, "generate_seconds": round(t_gen, 1), "train_seconds": round(t_train, 1)})
        if a.push_url:
            push(a.push_url, a.run, step, {
                "step": step, "reward_mean": r.mean().item(), "loss": loss.item(), "grad_norm": gn.item(),
                "generate_seconds": t_gen, "train_seconds": t_train,
                "generated_tokens": int(mask.sum().item()), "tokens_per_second": mask.sum().item() / t_gen})
    if a.result_file:
        device = str(next(model.parameters()).device)
        checks = {"device_is_neuron": device.startswith("neuron"),
                  "all_steps_ran": len(steps) == a.steps,
                  "gradient_nonzero": all(math.isfinite(s["grad_norm"]) and s["grad_norm"] > 0 for s in steps),
                  "weights_moved": all(s["max_param_change"] > 0 for s in steps)}
        with open(a.result_file, "w") as f:
            json.dump({"device": device, "steps": steps, "checks": checks}, f)
    print("[DONE] native GRPO ran generate + backward + optimizer step on device neuron")


if __name__ == "__main__":
    main()
