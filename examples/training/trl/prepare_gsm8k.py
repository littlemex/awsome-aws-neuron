"""Build GSM8K in a {messages, label} parquet layout from openai/gsm8k (MIT).

Each row gets a system turn asking for a boxed answer, the question as the user turn, and the number after the
final '####' of the reference solution as the label.

  python prepare_gsm8k.py --out-dir /work/gsm8k
"""

import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

SYSTEM_PROMPT = "You are a helpful assistant. Please put the answer within \\boxed{}."
SOURCE_REPO = "openai/gsm8k"
SOURCE_REVISION = "740312add88f781978c0658806c59bc2815b9866"


def convert(split: str, out_dir: Path) -> int:
    src = hf_hub_download(SOURCE_REPO, f"main/{split}-00000-of-00001.parquet", repo_type="dataset", revision=SOURCE_REVISION)
    df = pd.read_parquet(src)
    df["label"] = df["answer"].str.split("####").str[-1].str.strip()
    df["messages"] = [
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}] for q in df["question"]
    ]
    df[["question", "answer", "label", "messages"]].to_parquet(out_dir / f"{split}.parquet", index=False)
    return len(df)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        print(f"{split}: {convert(split, args.out_dir)} rows -> {args.out_dir / f'{split}.parquet'}")


if __name__ == "__main__":
    main()
