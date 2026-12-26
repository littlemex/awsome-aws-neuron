"""Times merlin's Ergo prefill MoE kernel (moe_ep_prefill) on one logical NeuronCore, with the served keyword arguments.

Run once per (round, side) by ab.sh, with PYTHONPATH pointing at one merlin checkout. Writes one JSON file with the
median time of every configuration and saves every output plane (as int16 bits) for the bitwise comparison.

  SIDE=base OUT=/work/r1-base.json OUTS_DIR=/work/outs python3 bench.py
Optional: CASES (default 4096:real,4096:hot,4096:uniform,1024:real), WFMT (default e4m1,e4m1-nopipe,fp8), ITERS (30).
"""

import json
import os
import statistics
import time

import torch

import libtorch_neuronx_lite  # noqa: F401  (names the "neuron" device)
from merlin.serving.ergo.neuron import runtime as RT
from merlin.serving.ergo.neuron.ops import moe, moe_e4m1, moe_layout
from merlin.serving.ergo.neuron.ops import moe_device as MD
from merlin.serving.ergo.sim.kernel_bench import _rand_fp8, _rand_pow2, generate_routing

H, I, E, E_L, K = 8192, 4096, 256, 4, 8  # Ergo's served shapes: hidden, expert width, experts, local experts, top-k
SIDE = os.environ["SIDE"]
CASES = os.environ.get("CASES", "4096:real,4096:hot,4096:uniform,1024:real").split(",")
WFMT = os.environ.get("WFMT", "e4m1,e4m1-nopipe,fp8").split(",")
ITERS = int(os.environ.get("ITERS", "30"))
WARMUP = 3
dev = torch.device("neuron:0")


def routing(T, skew, seed=0):
    """(ids, weights, this rank's local experts). `hot`: 44% of tokens send one slot to local expert 0."""
    if skew == "hot":
        ids, w = generate_routing(T, E, K, skew="uniform", seed=seed)
        sel = torch.rand(T, generator=torch.Generator().manual_seed(seed + 1)) < 0.44
        ids[sel & ~(ids == 0).any(1), 0] = 0
        return ids, w, torch.arange(0, E_L, dtype=torch.int64)
    ids, w = generate_routing(T, E, K, skew=skew, seed=seed)
    hot_rank = int(torch.bincount(ids.reshape(-1), minlength=E).argmax()) // E_L  # the rank on the critical path
    return ids, w, torch.arange(hot_rank * E_L, (hot_rank + 1) * E_L, dtype=torch.int64)


def weights(fmt, seed=0):
    """Random FP8 experts in the kernel layout (long-run, `dn_qb`), packed to 6-bit E4M1 when fmt == "e4m1"."""
    g = torch.Generator().manual_seed(seed)
    up, down = _rand_fp8(g, E_L, H, I), _rand_fp8(g, E_L, I, H)
    up_s, dn_s = _rand_pow2(g, E_L, I, lo=-12, hi=-8), _rand_pow2(g, E_L, H, lo=-10, hi=-6)
    nw = 1.0 + 0.1 * torch.randn(E_L, H, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2, qblocked=True)
    L = dict(up=ka["up"], up_s2t=ka["up_s2t"], down=ka["down"], ds=dn_s.float().contiguous(), nw=nw.float().contiguous())
    kw = {}
    if fmt == "e4m1":
        L["up"], _, _ = moe_e4m1.e4m1_weight(L["up"])
        L["down"], _, _ = moe_e4m1.e4m1_weight(L["down"])
        kw = moe_e4m1.kw(dict(e4m1=True))
    return {k: v.to(dev) for k, v in L.items()}, kw


def main():
    fn = MD._kern("ep_prefill")[2]
    rows = []
    for wf in WFMT:
        fmt, pipe = wf.split("-")[0], not wf.endswith("-nopipe")
        L, ekw = weights(fmt)
        for case in CASES:
            T, skew = int(case.split(":")[0]), case.split(":")[1]
            x = torch.randn(T, H, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16).to(dev)
            ids, w, local = routing(T, skew)
            W = E_L + -(-2 * min(T * (E_L - E_L // 2), T * K) // 128) + 1  # work-table rows, as kernel_bench sizes them
            tb = moe.prefill_tables_det_balanced(ids, w, local, W)
            args = (x, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"].to(dev),
                    tb["item_src"].to(dev), tb["n_items"].to(dev), tb["slot_w"].to(dev))
            # The served call (engine/moe_kl.py): dense bf16 planes, x_exact, fepi, dn_qb, pipe, e4m1 when packed.
            f = RT.compile(lambda *a: fn(*a[:-1], dn_qb=True, slot_w=a[-1], planes_bf16=True, x_exact=True,
                                         fepi=True, pipe=pipe, **ekw))
            out = f(*args).cpu().view(torch.int16)
            name = f"{wf}-{T}-{skew}"
            torch.save(out, os.path.join(os.environ["OUTS_DIR"], f"{name}-{SIDE}.pt"))
            for _ in range(WARMUP):
                RT.wait(f(*args))
            ts = []
            for _ in range(ITERS):
                t0 = time.perf_counter()
                RT.wait(f(*args))  # reads back one element: completes this execution only
                ts.append((time.perf_counter() - t0) * 1e6)
            rows.append(dict(config=name, weights=fmt, pipe=pipe, T=T, routing=skew,
                             items_per_program=[int(v) for v in tb["n_items"].reshape(-1).tolist()],
                             us_median=round(statistics.median(ts), 1)))
            print(f"[bench] {SIDE} {name} {rows[-1]['us_median']} us", flush=True)
    with open(os.environ["OUT"], "w") as fh:
        json.dump(rows, fh)


if __name__ == "__main__":
    main()
