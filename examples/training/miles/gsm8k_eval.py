"""Greedy GSM8K accuracy against the sglang-neuron engine this example already starts, using the tokenizer's own
chat template with the same kwargs training applies to the rollout prompts (enable_thinking: false), so training
and evaluation never see a different prompt format for the same model.

Run once before `train` starts and once after it finishes, while the engine is still serving; comparing the two
result files' "fixed_prompt_response" (the first test row, generated greedily) shows whether the weights the engine
serves changed after a sync (Issue #26), and "correct" before and after is the learning-run accuracy Issue #37 asks
for.

  python3 gsm8k_eval.py --model-dir /work/models/Qwen3-0.6B --test /work/datasets/gsm8k/test.parquet \
    --n 100 --max-new 256 --port 30000 --out /work/logs/eval_before.json
"""

import argparse
import json
import re
import urllib.request

import pandas as pd
from transformers import AutoTokenizer


def boxed_correct(text: str, label: str) -> bool:
    found = re.findall(r"\\boxed\{([^}]*)\}", text)
    return bool(found) and found[-1].replace(",", "").strip() == label.replace(",", "").strip()


def generate(url: str, text: str, max_new: int, return_logprob: bool = False) -> dict:
    payload = {"text": text, "sampling_params": {"temperature": 0, "max_new_tokens": max_new}}
    if return_logprob:
        payload["return_logprob"] = True
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        out = json.loads(resp.read())
    return out[0] if isinstance(out, list) else out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(a.model_dir)
    df = pd.read_parquet(a.test).head(a.n)
    url = f"http://localhost:{a.port}/generate"

    def templated(messages) -> str:
        return tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)

    correct = 0
    for messages, label in zip(df["messages"], df["label"]):
        out = generate(url, templated(messages), a.max_new)
        correct += boxed_correct(out.get("text", ""), label)

    fixed = generate(url, templated(df["messages"].iloc[0]), 8, return_logprob=True)
    result = {"n": len(df), "correct": correct, "fixed_prompt_response": fixed.get("text"),
              "fixed_prompt_logprobs": (fixed.get("meta_info") or {}).get("output_token_logprobs")}
    with open(a.out, "w") as f:
        json.dump(result, f)
    print(f"[INFO] GSM8K greedy accuracy: {correct}/{len(df)}", flush=True)


if __name__ == "__main__":
    main()
