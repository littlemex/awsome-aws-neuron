"""Writes a 4-prompt GSM8K train split and a 2-prompt validation split with SkyRL's own GSM8K script."""
import os
import runpy
import sys

import datasets

sys.argv = ["gsm8k_dataset.py", "--output_dir", "/work/data-full"]
runpy.run_path("/opt/SkyRL/examples/train/gsm8k/gsm8k_dataset.py", run_name="__main__")
os.makedirs("/work/data", exist_ok=True)
for split, rows in (("train", 4), ("validation", 2)):
    ds = datasets.load_dataset("parquet", data_files=f"/work/data-full/{split}.parquet")["train"]
    ds.select(range(rows)).to_parquet(f"/work/data/{split}.parquet")
print("[TRAINER] data ready")
