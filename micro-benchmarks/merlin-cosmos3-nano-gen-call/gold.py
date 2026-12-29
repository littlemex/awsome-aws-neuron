"""FP32 outputs of the captured calls from merlin's CPU reference, the accuracy yardstick.  python gold.py MODEL DIR NAMES"""

import sys

import torch
from merlin.serving.cosmos3_nano.model import core
from merlin.serving.cosmos3_nano.model.reference import Cosmos3Omni

model, out, names = sys.argv[1:4]
attend = core.attend
# Query chunks bound the memory of the FP32 score tensor (93 frames: 9360 queries x 9404 keys x 32 heads).
core.attend = lambda q, k, v, mask, q_chunk=None: attend(q, k, v, mask, q_chunk or (1024 if mask is None else None))
m = Cosmos3Omni.from_pretrained(model, dtype=torch.float32)
for n in names.split(","):
    outs = []
    for kw, _ in torch.load(f"{out}/{n}.pt", weights_only=False)["calls"]:
        o = m(**kw)
        outs.append((o[0][0] if isinstance(o, tuple) else o.sample[0]).float())
    torch.save(outs, f"{out}/{n}_fp32.pt")
    print(f"[gold] {n}", flush=True)
