#!/usr/bin/env python3
"""One xfer with many descriptors vs. one xfer per tensor, for a weight-sized set of small tensors.

A real checkpoint is not one flat buffer; it is hundreds of separately allocated parameter
tensors (nixl_common.qwen3_8b_like_tensors() stands in for one, ~400 tensors, 2 KiB to 1.2 GiB
each, shaped like a dense ~8B decoder). A weight-sync transport can either post nixl's own
"batched" multi-descriptor xfer (one initialize_xfer() call whose descriptor lists hold every
tensor's (address, size) pair) or post one xfer per tensor and wait for each before the next; this
measures the difference on real hardware rather than assuming the batched call's lower per-call
overhead matters at this tensor count and these sizes.

Registration happens once, for every tensor, regardless of mode (nixl's register_memory() does
not care how later xfers slice the registered range) -- only the transfer step differs between
"batched" (local and remote descriptor lists built once, with as many descriptors as tensors) and
"per-tensor" (the same two tensors' addresses, instead presented across N separate one-descriptor
lists, each the subject of its own initialize_xfer()).

  python3 tensor_bench.py --mode target    --device 0 --port 6500 --reps 3 --out /work/target.json
  python3 tensor_bench.py --mode initiator --device 0 --target-host <service-name> --port 6500 \
    --reps 3 --out /work/initiator.json
"""
import argparse
import json
import os
import sys
import time

from nixl_common import CORES_PER_DEVICE, efa_interface, qwen3_8b_like_tensors, slot_address

VERIFY_PATTERN = 0x5A
VERIFY_BYTES = 256


def make_agent(role: str, mem: str, backend: str, device: int, port: int):
    if backend == "LIBFABRIC":
        if mem != "neuron":
            raise SystemExit("--backend LIBFABRIC needs --mem neuron")
        os.environ["FI_EFA_IFACE"] = efa_interface(device)
    else:
        os.environ.setdefault("UCX_TLS", "tcp")
    from nixl_cu12 import nixl_agent, nixl_agent_config
    listen_port = port if role == "target" else 0
    config = nixl_agent_config(True, True, listen_port, backends=[backend])
    agent = nixl_agent(role, config)
    if backend not in agent.backends:
        raise SystemExit(f"[ERR] {backend} backend unavailable")
    return agent


def make_tensors(mem: str, device: int, shapes, fill: bool):
    import torch
    if mem == "neuron":
        first = device * CORES_PER_DEVICE
        os.environ["NEURON_RT_VISIBLE_CORES"] = f"{first}-{first + CORES_PER_DEVICE - 1}"
        import torch_neuronx  # noqa: F401
        dev = torch.device("neuron:0")
    else:
        dev = torch.device("cpu")
    tensors = []
    for _name, nbytes in shapes:
        t = torch.empty(nbytes, dtype=torch.uint8, device=dev)
        # Only tensors[0]'s first VERIFY_BYTES are ever read back by _verify(), so that is all
        # that needs a known value -- see fanout_bench.py's make_buffer() for why filling a whole
        # large flat uint8 tensor, not just the few bytes actually checked, is not just wasteful
        # but can fail outright: neuronx-cc's compiled fill_() kernel needs on the order of 8x the
        # tensor's own byte size as compiler working memory, which this repo's largest single
        # tensor here (up to 1.2 GiB, per this file's docstring) stays under the 24 GB per-
        # core-pair HBM ceiling for today, but filling only the checked prefix removes the
        # scaling risk entirely instead of relying on staying under that ceiling by margin.
        t[:min(nbytes, VERIFY_BYTES)].fill_(VERIFY_PATTERN if fill else 0)
        tensors.append(t)
    return tensors


def raw_tuples(mem: str, tensors):
    """[(addr, size, 0)] for every tensor, address space local to this process."""
    if mem == "neuron":
        return [(a, s, 0) for a, s in (slot_address(t) for t in tensors)]
    # CPU tensors: nixl's own reg/xfer-desc builders take the tensor objects directly, not an
    # address we compute ourselves (register_memory()/get_xfer_descs() walk the tensor's storage).
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["target", "initiator"], required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--target-host", default="")
    p.add_argument("--port", type=int, default=6500)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--mem", choices=["neuron", "cpu"], default="neuron")
    p.add_argument("--backend", choices=["LIBFABRIC", "UCX"], default="LIBFABRIC")
    p.add_argument("--out", default="/work/tensor_result.json")
    args = p.parse_args()

    shapes = qwen3_8b_like_tensors()
    n = len(shapes)
    total_bytes = sum(b for _, b in shapes)
    print(f"[{args.mode.upper()}] {n} tensors, {total_bytes / (1 << 20):.1f} MiB total, "
          f"mem={args.mem} backend={args.backend} device={args.device}", flush=True)

    # torch_neuronx (make_tensors) before nixl_cu12 (make_agent) in every process: see
    # fanout_bench.py's target_worker for why the other order is unreliable.
    tensors = make_tensors(args.mem, args.device, shapes, fill=(args.mode == "target"))
    agent = make_agent(args.mode, args.mem, args.backend, args.device, args.port)
    tuples = raw_tuples(args.mem, tensors)

    if args.mem == "neuron":
        reg_descs = agent.get_reg_descs([(a, s, 0, "") for a, s, _ in tuples], "VRAM")
        if not agent.register_memory(reg_descs, backends=[args.backend]):
            raise SystemExit("[ERR] VRAM registration failed")
        combined_local = agent.get_xfer_descs([(a, s, 0) for a, s, _ in tuples], "VRAM")
        single_local = [agent.get_xfer_descs([(a, s, 0)], "VRAM") for a, s, _ in tuples]
    else:
        reg_descs = agent.register_memory(tensors)
        combined_local = agent.get_xfer_descs(tensors)
        single_local = [agent.get_xfer_descs([t]) for t in tensors]

    if args.mode == "target":
        while not agent.check_remote_metadata("initiator"):
            time.sleep(0.02)
        agent.send_notif("initiator", b"combined|" + agent.get_serialized_descs(combined_local))
        for i, d in enumerate(single_local):
            agent.send_notif("initiator", f"single{i}|".encode() + agent.get_serialized_descs(d))
        # +1 for the initiator's own untimed priming transfer below, before its timed reps.
        expected = 1 + args.reps * (1 + n)
        done = 0
        while done < expected:
            notifs = agent.get_new_notifs()
            done += len(notifs.get("initiator", []))
            time.sleep(0.01)
        print(f"[TARGET] observed {done}/{expected} completions, exiting", flush=True)
        agent.deregister_memory(reg_descs)
        return

    # initiator
    agent.fetch_remote_metadata("target", args.target_host, args.port)
    agent.send_local_metadata(args.target_host, args.port)

    combined_remote = None
    single_remote = {}
    while combined_remote is None or len(single_remote) < n:
        notifs = agent.get_new_notifs()
        for payload in notifs.get("target", []):
            tag, blob = payload.split(b"|", 1)
            if tag == b"combined":
                combined_remote = agent.deserialize_descs(blob)
            else:
                single_remote[int(tag[len(b"single"):])] = agent.deserialize_descs(blob)
        time.sleep(0.02)
    while not agent.check_remote_metadata("target"):
        time.sleep(0.02)
    single_remote = [single_remote[i] for i in range(n)]

    def do_xfer(local_descs, remote_descs, tag, fatal=True):
        handle = agent.initialize_xfer("READ", local_descs, remote_descs, "target", tag)
        state = agent.transfer(handle)
        if state == "ERR":
            if fatal:
                raise SystemExit(f"[ERR] post failed ({tag})")
            raise RuntimeError(f"post failed ({tag})")
        while True:
            state = agent.check_xfer_state(handle)
            if state == "ERR":
                if fatal:
                    raise SystemExit(f"[ERR] xfer failed ({tag})")
                raise RuntimeError(f"xfer failed ({tag})")
            if state == "DONE":
                break
        agent.release_xfer_handle(handle)

    # The real cluster's two Jobs start within the same second, unlike every ad-hoc kubectl-exec
    # test (where the target process was always started first by hand); the initiator's first
    # createXferReq can then intermittently hit NIXL_ERR_NOT_FOUND ("no potential backend found")
    # even though the metadata/notif exchange above already completed -- the same race
    # fanout_bench.py's prime() documents and retries for its own first transfer per device.
    # One untimed, retried transfer here (counted by target's `expected` above) flushes it out
    # before it can land inside a timed rep.
    for attempt in range(10):
        try:
            do_xfer(combined_local, combined_remote, b"prime", fatal=False)
            break
        except RuntimeError as e:
            if attempt == 9:
                raise SystemExit(f"[ERR] priming transfer never succeeded: {e}")
            time.sleep(0.3)

    batched_times = []
    for r in range(args.reps):
        t0 = time.perf_counter()
        do_xfer(combined_local, combined_remote, f"batched{r}".encode())
        batched_times.append(time.perf_counter() - t0)
    batched_verified = _verify(args.mem, tensors[0])

    per_tensor_times = []
    for r in range(args.reps):
        t0 = time.perf_counter()
        for i in range(n):
            do_xfer(single_local[i], single_remote[i], f"single{i}r{r}".encode())
        per_tensor_times.append(time.perf_counter() - t0)
    per_tensor_verified = _verify(args.mem, tensors[0])

    result = {
        "tensor_count": n,
        "total_bytes": total_bytes,
        "batched_seconds": batched_times,
        "batched_GBps": [(total_bytes / t) / 1e9 for t in batched_times],
        "per_tensor_seconds": per_tensor_times,
        "per_tensor_GBps": [(total_bytes / t) / 1e9 for t in per_tensor_times],
        "speedup_batched_over_per_tensor": [pt / bt for pt, bt in zip(per_tensor_times, batched_times)],
        "batched_verified": batched_verified,
        "per_tensor_verified": per_tensor_verified,
    }
    print(f"[INIT] batched    seconds={['%.4f' % t for t in batched_times]} "
          f"GB/s={['%.3f' % g for g in result['batched_GBps']]}", flush=True)
    print(f"[INIT] per-tensor seconds={['%.4f' % t for t in per_tensor_times]} "
          f"GB/s={['%.3f' % g for g in result['per_tensor_GBps']]}", flush=True)
    print(f"[INIT] speedup (per-tensor time / batched time) = "
          f"{['%.2f' % s for s in result['speedup_batched_over_per_tensor']]}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    agent.remove_remote_agent("target")
    agent.deregister_memory(reg_descs)
    print(f"[INIT] wrote {args.out}", flush=True)


def _verify(mem, tensor):
    head = tensor[:VERIFY_BYTES].cpu() if mem == "neuron" else tensor[:VERIFY_BYTES]
    return bool((head == VERIFY_PATTERN).all().item())


if __name__ == "__main__":
    main()
