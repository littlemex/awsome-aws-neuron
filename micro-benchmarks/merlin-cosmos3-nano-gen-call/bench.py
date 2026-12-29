"""One process group, one tree: every fixture call through the full 36-layer device backbone at TP=4.

    PYTHONPATH=<tree> python bench.py --model M --fixtures DIR --out OUT.json --outs DIR [--reps 6]

Per fixture call: an untimed pass on the captured input (compiles, prompt tower, accuracy output), then `reps` timed
denoising-step calls with the prompt's K/V cached, each on its own input; their outputs are saved and compared too.
The harness is the task's: only the modules under merlin.serving.cosmos3_nano come from the tree.
"""
import argparse
import hashlib
import json
import statistics
import sys
import time

FIXTURES = ("t2i256", "t2i480", "t2v480_93")


def _bits(t):
    import torch

    return hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def _step(kw, k):
    """The call of another denoising step: the same prompt and shapes, latents moved by seeded noise. No two timed
    calls of a run share an input, so a remembered output is a wrong output."""
    import torch

    g = torch.Generator().manual_seed(1000 + k)
    return dict(kw, vision_tokens=[t + (0.1 * t.float().std() * torch.randn(t.shape, generator=g)).to(t.dtype)
                                   for t in kw["vision_tokens"]])


def _main(rank, world, a):
    import torch
    from merlin.serving.cosmos3_nano.neuron.driver import DeviceBackbone, Driver, follow
    from merlin.serving.cosmos3_nano.neuron.engine import TPEngine

    eng = TPEngine(a.model, rank, world, log=lambda *x: None)
    names = a.names.split(",")
    fx = {n: torch.load(f"{a.fixtures}/{n}.pt", weights_only=False)["calls"] for n in names} if rank == 0 else None
    # Hash what every rank's gen returns in the untimed first pass: the replicated state must agree bit for bit.
    state, hashes, gen = {"on": True}, [], eng.gen

    def spy(*args, **kw):
        out = gen(*args, **kw)
        if state["on"] and len(hashes) < 2 * len(names):
            hashes.append(None if out is None else _bits(out))
        return out

    eng.gen = spy
    if rank != 0:
        follow(eng)
    else:
        from merlin.serving.cosmos3_nano.model.reference import Cosmos3Omni
        from merlin.serving.cosmos3_nano.model.weights import Source, load_heads

        drv, rows = Driver(eng, world), []
        try:
            m = Cosmos3Omni(eng.cfg, load_heads(Source(a.model), eng.cfg, with_lm_head=False), DeviceBackbone(drv),
                            cache_und=True)
            for n in names:  # untimed: compiles, und towers, accuracy outputs
                for i, (kw, want) in enumerate(fx[n]):
                    out = m(**kw)
                    out = out[0][0] if isinstance(out, tuple) else out.sample[0]
                    torch.save(out, f"{a.outs}/{n}-{i}.pt")
            state["on"], outs = False, []
            for n in names:
                for i, (kw, want) in enumerate(fx[n]):
                    ts, steps = [], [_step(kw, k) for k in range(a.reps)]
                    for s in steps:
                        t = time.perf_counter()
                        out = m(**s)
                        ts.append(1e3 * (time.perf_counter() - t))
                        out = out[0][0] if isinstance(out, tuple) else out.sample[0]
                        outs.append(out.clone())
                    torch.save(outs, f"{a.outs}/{n}-{i}-steps.pt")
                    outs = []
                    rows.append(dict(config=f"{n}-{i}", ms=statistics.median(ts), ms_min=min(ts), ms_max=max(ts)))
        finally:
            drv.stop()
        with open(a.out, "w") as f:
            json.dump(rows, f)
    with open(f"{a.out}.rank{rank}", "w") as f:
        json.dump(hashes, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("--model", "--fixtures", "--out", "--outs"):
        ap.add_argument(k, required=True)
    ap.add_argument("--names", default=",".join(FIXTURES))
    ap.add_argument("--reps", type=int, default=6)
    a = ap.parse_args()
    from merlin.serving.cosmos3_nano.neuron.launch import spawn

    sys.exit(spawn(_main, [0, 1, 2, 3], 29631, a))
