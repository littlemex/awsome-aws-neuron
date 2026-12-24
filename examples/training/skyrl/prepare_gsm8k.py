"""Writes a 4-prompt GSM8K train split and a 2-prompt validation split with SkyRL's own GSM8K script.

The script loads openai/gsm8k without a revision; the dataset is pinned here by passing one to every load.
"""
import functools
import os
import runpy
import sys

import datasets

GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
load_dataset = datasets.load_dataset
datasets.load_dataset = functools.partial(load_dataset, revision=GSM8K_REVISION)

sys.argv = ["gsm8k_dataset.py", "--output_dir", "/work/data-full"]
runpy.run_path("/opt/SkyRL/examples/train/gsm8k/gsm8k_dataset.py", run_name="__main__")
os.makedirs("/work/data", exist_ok=True)
for split, rows in (("train", 4), ("validation", 2)):
    ds = load_dataset("parquet", data_files=f"/work/data-full/{split}.parquet")["train"]
    ds.select(range(rows)).to_parquet(f"/work/data/{split}.parquet")
print("[TRAINER] data ready")
