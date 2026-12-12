"""torch.distributed.all_to_all_single with uneven splits on a 2-rank "neuron" process group.

Run on one trn2.3xlarge (LNC=2) with two ranks:

    NEURON_RT_VISIBLE_CORES=0-1 torchrun --nproc-per-node 2 alltoall_uneven_2rank.py

A 2-rank group cannot use the NKI all_to_all_v kernel, so NeuronBackend::alltoall_base takes the padded even
all-to-all fallback. Every case sends known values and checks what each rank receives. S[r][j] is the number of
rows rank r sends to rank j.
"""
import torch
import torch.distributed as dist

CASES = (
    # name, S, trailing dims
    ("even 2-D (control)", [[2, 2], [2, 2]], (4,)),
    ("uneven 2-D, equal largest chunk", [[1, 2], [1, 2]], (4,)),
    ("uneven 1-D, equal largest chunk", [[1, 2], [1, 2]], ()),
    ("uneven 1-D, largest chunk 1 vs 2", [[1, 1], [2, 2]], ()),
    ("uneven 1-D, largest chunk 2 vs 3", [[2, 2], [3, 3]], ()),
)


def rows(n, tail, value):
    return torch.arange(n, dtype=torch.float32).reshape(n, *([1] * len(tail))).expand(n, *tail) + value


def main() -> None:
    dist.init_process_group("neuron")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 2, "this repro is about 2-rank groups"
    dev = torch.device("neuron")
    for name, S, tail in CASES:
        send = S[rank]
        recv = [S[j][rank] for j in range(world)]
        x = torch.cat([rows(n, tail, 100 * rank + 10 * j) for j, n in enumerate(send)]).contiguous()
        want = torch.cat([rows(recv[j], tail, 100 * j + 10 * rank) for j in range(world)])
        y = torch.full((sum(recv), *tail), -1.0, device=dev)
        try:
            dist.all_to_all_single(y, x.to(dev), output_split_sizes=recv, input_split_sizes=send)
            torch.accelerator.synchronize()
            ok = torch.equal(y.cpu(), want)
            print(f"[{'PASS' if ok else 'WRONG'}] rank {rank}: {name}: send {send} recv {recv}", flush=True)
        except Exception as exc:
            print(f"[FAIL] rank {rank}: {name}: {type(exc).__name__}: {str(exc).splitlines()[0][:160]}", flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
