"""One process group: decodes the clip of decode_ref.py on the chip.   PYTHONPATH=<tree> python decode_bench.py MODEL REF.pt OUT REPS

Untimed first: the clip itself (compiles, accuracy output). Timed: the same latents mirrored, upside down and both, so that no
timed decode repeats an earlier input."""

import json
import sys
import time


def _main(rank, world, a):
    import torch
    import torch.distributed as dist
    from merlin.serving.cosmos3_nano.neuron.vae import build_decoder

    model, ref, out, reps = a[0], a[1], a[2], int(a[3])
    z = torch.load(ref, weights_only=False)["z"].contiguous()
    d = build_decoder(model, rank, world)
    first = d.decode(z)
    ts, finite = [], True
    for dims in ((4,), (3,), (3, 4))[:reps]:
        zk = z.flip(dims).contiguous()
        dist.all_reduce(torch.zeros(1))
        t = time.perf_counter()
        y = d.decode(zk)
        dist.all_reduce(torch.zeros(1))
        ts.append(time.perf_counter() - t)
        if rank == 0:
            finite &= y.shape == first.shape and bool(torch.isfinite(y).all()) and not torch.equal(y, first)
    if rank == 0:
        n = torch.load(ref, weights_only=False)["fp32"].shape[2]
        torch.save(first[:, :, :n].float(), out + ".pt")
        with open(out + ".json", "w") as f:
            json.dump(dict(seconds=ts, frames=first.shape[2], timed_outputs_ok=finite), f)


if __name__ == "__main__":
    from merlin.serving.cosmos3_nano.neuron.launch import spawn

    sys.exit(spawn(_main, [0, 1, 2, 3], 29632, sys.argv[1:]))
