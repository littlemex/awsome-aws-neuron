#!/usr/bin/env python3
"""Aggregate bandwidth of N devices moving weight-sized buffers over N EFA interfaces in parallel.

A real training-to-inference weight sync (the motivation in README.md) does not move one tensor
over one NIC: it moves the whole model, one shard per device, with every device's NIC busy at
once. This measures that: for a concurrency level k (1, 2, 4, 8, 16 devices), k device pairs --
one on the target pod, one on the initiator pod, each through its own EFA interface
(nixl_common.efa_interface) -- transfer the same size buffer at the same moment (a
multiprocessing.Barrier on the initiator side holds every device's transfer call until every
device in this phase has finished its own connection setup), and the aggregate bandwidth is
k * size / max(per-device elapsed time in that round) -- the slowest device in the round, not the
sum of each device's solo bandwidth, which is what would be reported if they were timed one at a
time instead of together.

--backend LIBFABRIC (default) is the HBM-to-EFA path nixl-matrix/NIXL-MATRIX.md section 3.4
already proved on a single device pair; this generalizes it to many. --backend UCX is the
fallback this repository's README.md, "Known limits" section explains: ordinary host DRAM over
whatever network the pod has (no EFA, no Neuron HBM registration), for a cluster or CI runner
without EFA interfaces. UCX devices do not each get their own NIC the way LIBFABRIC devices do, so
raising its concurrency does not raise its aggregate bandwidth the way it does for LIBFABRIC; it
exists so this example still runs end to end somewhere without EFA, not to make a scaling claim.

  python3 fanout_bench.py --mode target --devices 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    --concurrency 1,2,4,8,16 --sizes-mib 1024,4096 --reps 3 --port-base 6000 --out /work/target.json
  python3 fanout_bench.py --mode initiator --target-host <service-name> --devices 0,...,15 \
    --concurrency 1,2,4,8,16 --sizes-mib 1024,4096 --reps 3 --port-base 6000 --out /work/initiator.json
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

from nixl_common import CORES_PER_DEVICE, efa_interface, slot_address

VERIFY_PATTERN = 0xA5  # non-zero fill the target side writes, so the initiator's read-back check
                        # (closes NIXL-MATRIX.md section 4 item 3: "Neuron HBM 版にはまだ検証
                        # コードが無い") can tell a real transfer happened from an all-zero buffer
                        # nixl never actually moved.
VERIFY_BYTES = 1024


def make_buffer(mem: str, device: int, nbytes: int, fill: bool):
    import torch
    if mem == "neuron":
        # Each device-worker is its own forked process: without this, torch_neuronx's runtime
        # init tries to claim every logical NeuronCore of the node (64 on trn2.48xlarge) on its
        # first "neuron" op, so the second worker process to reach this line finds 0 cores left
        # and fails ("Requested:64 Available:0"), even though it only ever uses one device's 4.
        first = device * CORES_PER_DEVICE
        os.environ["NEURON_RT_VISIBLE_CORES"] = f"{first}-{first + CORES_PER_DEVICE - 1}"
        import torch_neuronx  # noqa: F401
        # NEURON_RT_VISIBLE_CORES re-numbers the cores this process can see starting at 0, so
        # "neuron:0" here is global core `first`, not global core 0 -- not nixl_common.torch_device(),
        # which assumes no such restriction (see tensor_bench.py, a single process, one device).
        dev = torch.device("neuron:0")
        buf = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    else:
        dev = torch.device("cpu")
        buf = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    buf.fill_(VERIFY_PATTERN if fill else 0)
    return buf


def make_agent(role: str, mem: str, backend: str, device: int, port: int):
    if backend == "LIBFABRIC":
        if mem != "neuron":
            raise SystemExit("--backend LIBFABRIC needs --mem neuron (EFA is wired to Neuron HBM, not host DRAM, on this cluster)")
        os.environ["FI_EFA_IFACE"] = efa_interface(device)
        from nixl_cu12 import nixl_agent, nixl_agent_config
    else:
        from nixl_cu12 import nixl_agent, nixl_agent_config
        os.environ.setdefault("UCX_TLS", "tcp")
    listen_port = port if role == "target" else 0
    config = nixl_agent_config(True, True, listen_port, backends=[backend])
    agent = nixl_agent(role, config)
    if backend not in agent.backends:
        raise SystemExit(f"[ERR] {backend} backend unavailable on device {device}")
    return agent


def register(agent, mem: str, buf, backend: str):
    if mem == "neuron":
        addr, size = slot_address(buf)
        descs = agent.get_reg_descs([(addr, size, 0, "")], "VRAM")
        if not agent.register_memory(descs, backends=[backend]):
            raise SystemExit("[ERR] VRAM registration failed")
        return descs, (addr, size)
    descs = agent.register_memory(buf)
    return descs, None


def target_worker(device, port, size_bytes, reps, mem, backend, result_q):
    agent = make_agent("target", mem, backend, device, port)
    buf = make_buffer(mem, device, size_bytes, fill=True)
    reg_descs, raw = register(agent, mem, buf, backend)
    while not agent.check_remote_metadata("initiator"):
        time.sleep(0.02)
    if mem == "neuron":
        addr, size = raw
        xfer_descs = agent.get_xfer_descs([(addr, size, 0)], "VRAM")
    else:
        xfer_descs = agent.get_xfer_descs([buf])
    agent.send_notif("initiator", agent.get_serialized_descs(xfer_descs))
    done = 0
    while done < reps:
        notifs = agent.get_new_notifs()
        done += len(notifs.get("initiator", []))
        time.sleep(0.01)
    agent.deregister_memory(reg_descs)
    result_q.put((device, "target_ok"))


def initiator_worker(device, target_host, port, size_bytes, reps, mem, backend, verify, barrier, result_q):
    agent = make_agent("initiator", mem, backend, device, port)
    buf = make_buffer(mem, device, size_bytes, fill=False)
    reg_descs, raw = register(agent, mem, buf, backend)
    agent.fetch_remote_metadata("target", target_host, port)
    agent.send_local_metadata(target_host, port)

    target_descs = None
    while target_descs is None:
        notifs = agent.get_new_notifs()
        for payload in notifs.get("target", []):
            target_descs = agent.deserialize_descs(payload)
        time.sleep(0.02)
    while not agent.check_remote_metadata("target"):
        time.sleep(0.02)

    times = []
    for r in range(reps):
        if mem == "neuron":
            addr, size = raw
            init_descs = agent.get_xfer_descs([(addr, size, 0)], "VRAM")
        else:
            init_descs = agent.get_xfer_descs([buf])
        barrier.wait()
        t0 = time.perf_counter()
        handle = agent.initialize_xfer("READ", init_descs, target_descs, "target", f"d{device}r{r}".encode())
        state = agent.transfer(handle)
        if state == "ERR":
            result_q.put((device, "error", f"post failed rep {r}"))
            sys.exit(1)
        while True:
            state = agent.check_xfer_state(handle)
            if state == "ERR":
                result_q.put((device, "error", f"xfer failed rep {r}"))
                sys.exit(1)
            if state == "DONE":
                break
        dt = time.perf_counter() - t0
        times.append(dt)
        agent.release_xfer_handle(handle)

    verified = None
    if verify:
        if mem == "neuron":
            head = buf[:VERIFY_BYTES].cpu()
        else:
            head = buf[:VERIFY_BYTES]
        verified = bool((head == VERIFY_PATTERN).all().item())

    result_q.put((device, "times", times, verified))
    agent.remove_remote_agent("target")
    agent.deregister_memory(reg_descs)


def run_phase(mode, devices, target_host, port_base, size_bytes, reps, mem, backend, verify_devices):
    ctx = mp.get_context("fork")
    result_q = ctx.Queue()
    if mode == "target":
        procs = [ctx.Process(target=target_worker, args=(d, port_base + d, size_bytes, reps, mem, backend, result_q))
                 for d in devices]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        out = {}
        for _ in devices:
            d, status = result_q.get()
            out[d] = status
        return out

    barrier = ctx.Barrier(len(devices))
    procs = [ctx.Process(target=initiator_worker,
                          args=(d, target_host, port_base + d, size_bytes, reps, mem, backend, d in verify_devices,
                                barrier, result_q))
             for d in devices]
    for p in procs:
        p.start()
    per_device = {}
    verified = {}
    errors = []
    for _ in devices:
        msg = result_q.get()
        if msg[1] == "error":
            errors.append(msg)
        else:
            d, _, times, v = msg
            per_device[d] = times
            if v is not None:
                verified[d] = v
    for p in procs:
        p.join()
    if errors:
        raise SystemExit(f"[ERR] initiator workers failed: {errors}")
    return per_device, verified


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["target", "initiator"], required=True)
    p.add_argument("--devices", required=True, help="comma-separated full device roster, e.g. 0,1,...,15")
    p.add_argument("--concurrency", default="1,2,4,8,16")
    p.add_argument("--sizes-mib", default="1024,4096")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--port-base", type=int, default=6000)
    p.add_argument("--target-host", default="")
    p.add_argument("--mem", choices=["neuron", "cpu"], default="neuron")
    p.add_argument("--backend", choices=["LIBFABRIC", "UCX"], default="LIBFABRIC")
    p.add_argument("--out", default="/work/fanout_result.json")
    args = p.parse_args()

    devices = [int(d) for d in args.devices.split(",")]
    levels = sorted({min(int(k), len(devices)) for k in args.concurrency.split(",")})
    sizes_mib = [int(s) for s in args.sizes_mib.split(",")]

    print(f"[{args.mode.upper()}] devices={devices} levels={levels} sizes_mib={sizes_mib} mem={args.mem} backend={args.backend}",
          flush=True)

    phases = []
    for size_mib in sizes_mib:
        for k in levels:
            phases.append((size_mib, devices[:k]))

    results = []
    for phase_idx, (size_mib, devices_k) in enumerate(phases):
        size_bytes = size_mib * 1024 * 1024
        k = len(devices_k)
        # Each phase gets its own port range (port_base + phase_idx * 100, spaced beyond the
        # largest device count of 16): reusing a device's port across phases hit a stale-listener
        # race at k=4 and above (the previous phase's target process for that port had not fully
        # released it before the next phase's fresh process tried to bind it), surfacing as
        # nixl's createXferReq "no potential backend found" rather than a clean bind error.
        phase_port_base = args.port_base + phase_idx * 100
        print(f"[{args.mode.upper()}] phase size={size_mib}MiB k={k} devices={devices_k} port_base={phase_port_base}",
              flush=True)
        if args.mode == "target":
            status = run_phase("target", devices_k, None, phase_port_base, size_bytes, args.reps, args.mem,
                                args.backend, set())
            results.append({"size_mib": size_mib, "k": k, "devices": devices_k, "target_status": status})
        else:
            verify_devices = {devices_k[0]} if devices_k else set()  # one device per phase is enough evidence
            per_device, verified = run_phase("initiator", devices_k, args.target_host, phase_port_base, size_bytes,
                                              args.reps, args.mem, args.backend, verify_devices)
            per_rep_gbps = []
            for r in range(args.reps):
                round_times = [per_device[d][r] for d in devices_k]
                round_time = max(round_times)
                per_rep_gbps.append((k * size_bytes / round_time) / 1e9)
            results.append({
                "size_mib": size_mib, "k": k, "devices": devices_k,
                "per_device_seconds": {str(d): per_device[d] for d in devices_k},
                "aggregate_GBps": per_rep_gbps,
                "verified": verified,
            })
            print(f"[INIT] size={size_mib}MiB k={k:2d} aggregate_GB/s={['%.3f' % g for g in per_rep_gbps]} "
                  f"verified={verified}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[{args.mode.upper()}] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
