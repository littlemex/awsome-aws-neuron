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

--backend LIBFABRIC (default) is the HBM-to-EFA path an earlier single-device-pair check
already proved; this generalizes it to many. --backend UCX is the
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
import threading
import time

from nixl_common import CORES_PER_DEVICE, efa_interface, slot_address

VERIFY_PATTERN = 0xA5  # non-zero fill the target side writes, so the initiator's read-back check
                        # (closing the gap an earlier single-device check left open: it never
                        # verified Neuron HBM's contents after the transfer) can tell a real
                        # transfer happened from an all-zero buffer nixl never actually moved.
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
    # Only the first VERIFY_BYTES are ever read back by _verify()/the caller below, so only they
    # need a known value -- buf.fill_(...) over the *whole* buffer looked harmless at 1GiB (just
    # the noisy, already-documented "BIR verification failed / illegal reinterpretable shape"
    # compile warning, since neuronx-cc falls back to a slower eager path for a flat uint8 tensor
    # this large) but at 4GiB it is fatal, not noisy: the compiler's own static check reported
    # needing 32GB of input+output for that one fill_() op against a 24GB-per-core-pair HBM bank
    # (NeuronHloVerifier: "Size of total input and output tensors exceeds HBM limit of
    # Trainium2... Needed 34,359,738,368 bytes (32 GB) vs. available 25,769,803,776 bytes (24
    # GB)"), independent of anything else resident -- i.e. this was never a race or a resource
    # leak, it is this op's own cost scaling with the full buffer instead of the few bytes this
    # benchmark actually checks. Slicing the fill to VERIFY_BYTES keeps that op's cost constant
    # regardless of nbytes and is what let a 4GiB buffer compile and run at all.
    buf[:VERIFY_BYTES].fill_(VERIFY_PATTERN if fill else 0)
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
    # Every device's agent must have a name unique across the whole pod, not just the literal
    # "target"/"initiator": each device worker is its own OS process, but k>=2 of them run at
    # once on the same pod, and two processes simultaneously registering a nixl agent under the
    # identical name "target" (or "initiator") is exactly the condition -- present at k=2 and
    # above, never at k=1 -- that produced the intermittent NIXL_ERR_NOT_FOUND / "no potential
    # backend found" this file used to retry around instead of avoiding. f"{role}{device}" keeps
    # every agent name distinct per device while staying deterministic so the peer pod's worker
    # for the same device index can address it without any extra coordination.
    agent = nixl_agent(f"{role}{device}", config)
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


def wait_until(deadline, what, poll):
    """Call poll() until it returns truthy or deadline (a time.monotonic() value) passes."""
    while True:
        v = poll()
        if v:
            return v
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.02)


def target_worker(device, port, size_bytes, reps, mem, backend, result_q):
    # torch_neuronx (via make_buffer) must finish importing and initialize the Neuron runtime for
    # this process's device *before* nixl_cu12 is imported (via make_agent): importing them in the
    # other order, or concurrently across several of these forked processes, intermittently either
    # left createXferReq unable to find a backend for some devices or hung the whole worker inside
    # nixl_cu12's own import (a known caveat for this pair of libraries: importing nixl_cu12 and
    # torch_neuronx in the same process in the wrong order, or concurrently, can hang) -- this ordering, the start
    # delay in run_phase(), and the deadline on every wait below (so one worker's failure cannot
    # block the others at the barrier, or this process's own caller, forever) are what made every
    # concurrency level in README.md's table reproduce. 90s matches initiator_worker's own budget
    # for its up-to-3 connect-and-prime rounds (see its comment): this process just needs to
    # still be here, waiting, whenever the initiator's side finally gets through.
    try:
        deadline = time.monotonic() + 90
        buf = make_buffer(mem, device, size_bytes, fill=True)
        agent = make_agent("target", mem, backend, device, port)
        reg_descs, raw = register(agent, mem, buf, backend)
        peer = f"initiator{device}"  # this device's counterpart agent name, see make_agent()
        wait_until(deadline, "initiator metadata", lambda: agent.check_remote_metadata(peer))
        if mem == "neuron":
            addr, size = raw
            xfer_descs = agent.get_xfer_descs([(addr, size, 0)], "VRAM")
        else:
            xfer_descs = agent.get_xfer_descs([buf])
        serialized = agent.get_serialized_descs(xfer_descs)
        expected = reps + 1  # the initiator's one untimed priming transfer, plus reps real ones
        done = 0
        next_send = 0.0
        while done < expected:
            if time.monotonic() > deadline:
                raise TimeoutError(f"timed out waiting for {expected} completions, saw {done}")
            # Resend this descriptor notif every 2s instead of once: it is a fire-and-forget
            # message, and initiator_worker's connect() can retry its own side of the handshake
            # up to 3 times (see its comment on NIXL_ERR_NOT_FOUND) -- but that retry only helps
            # if a *fresh* notif is still coming. The very first send can be lost to the same
            # class of race the retries there exist for (observed: this side's own
            # check_remote_metadata(peer) turning true, confirming the connection, with the one
            # notif it sent immediately after never once reaching the initiator across all 3 of
            # its reconnect rounds) and target_worker had nothing left to resend, since it only
            # ever sent once. Resending here is free -- the initiator only reads box[0], so
            # duplicates are harmless -- and it is what actually fixed the k=4 case where this
            # looked, from a safe distance, like an initiator-side connection problem.
            if time.monotonic() >= next_send:
                agent.send_notif(peer, serialized)
                next_send = time.monotonic() + 2.0
            notifs = agent.get_new_notifs()
            done += len(notifs.get(peer, []))
            time.sleep(0.01)
        agent.deregister_memory(reg_descs)
        result_q.put((device, "target_ok"))
    except Exception as e:  # noqa: BLE001 -- see comment above: report, never hang the parent
        result_q.put((device, f"error: {type(e).__name__}: {e}"))


def initiator_worker(device, target_host, port, size_bytes, reps, mem, backend, verify, barrier, result_q):
    try:
        # 90s total, spent as up to 3 independent connect-and-prime rounds (see below) of up to
        # 20s each plus the timed reps loop: generous enough that a single stuck round cannot, by
        # itself, consume the whole budget and leave no time for the rounds after it (that
        # happened with a single flat 60s deadline shared by every wait_until call below).
        deadline = time.monotonic() + 90
        buf = make_buffer(mem, device, size_bytes, fill=False)  # torch_neuronx before nixl_cu12
        agent = make_agent("initiator", mem, backend, device, port)
        reg_descs, raw = register(agent, mem, buf, backend)
        peer = f"target{device}"  # this device's counterpart agent name, see make_agent()

        def connect(round_deadline):
            # The target pod's listener for this phase's port may not be bound yet when this
            # process reaches here: run_phase()'s start stagger only orders devices *within* one
            # pod, there is no barrier between the two pods at phase start, and Neuron/LIBFABRIC
            # setup time per device is not perfectly matched between the target and initiator
            # processes for the same device index. A single one-shot fetch_remote_metadata() then
            # is a connect() that can race a target listener that is not up yet ("Connection
            # refused" in nixl_listener.cpp), and nothing retries it afterwards -- the descriptor-
            # notif wait below would just time out at the full per-phase deadline instead of
            # recovering. Retrying the connect itself (it is idempotent: "go get the metadata
            # again") until the target's metadata is actually visible is what made k=8's phase
            # transitions reliable instead of occasionally dying here.
            next_attempt = 0.0
            while not agent.check_remote_metadata(peer):
                if time.monotonic() > round_deadline:
                    raise TimeoutError(f"timed out connecting to {peer}")
                if time.monotonic() >= next_attempt:
                    agent.fetch_remote_metadata(peer, target_host, port)
                    agent.send_local_metadata(target_host, port)
                    next_attempt = time.monotonic() + 2.0
                time.sleep(0.05)
            box = []

            def got_target_descs():
                for payload in agent.get_new_notifs().get(peer, []):
                    box.append(agent.deserialize_descs(payload))
                return box

            wait_until(round_deadline, "target's descriptor notif", got_target_descs)
            return box[0]

        def prime(target_descs, prime_descs, round_deadline):
            # One untimed transfer before the timed reps below, to flush out
            # NIXL_ERR_NOT_FOUND ("no potential backend found" in createXferReq) before it can
            # land inside a timed rep. target_worker expects exactly reps + 1 completions to match
            # (this transfer plus the real reps), whichever connect() round below finally supplies
            # it.
            handle = agent.initialize_xfer("READ", prime_descs, target_descs, peer, f"d{device}prime".encode())
            if agent.transfer(handle) == "ERR":
                raise RuntimeError("priming transfer post failed")
            prime_deadline = min(round_deadline, time.monotonic() + 10)
            while True:
                state = agent.check_xfer_state(handle)
                if state == "DONE":
                    break
                if state == "ERR":
                    raise RuntimeError("priming transfer failed")
                if time.monotonic() > prime_deadline:
                    raise TimeoutError("priming transfer did not complete within 10s")
            agent.release_xfer_handle(handle)

        # This single-device NIXL_ERR_NOT_FOUND was this example's biggest open
        # question, and had several different causes found by reading which side's log showed it
        # and what it said: (1) at k=2 and above, every target-side worker used to register its
        # nixl agent under the literal name "target" and every initiator-side worker under
        # "initiator", so two or more *different OS processes on the same pod* were always
        # simultaneously claiming the identical agent name -- fixed by make_agent()'s
        # f"{role}{device}" name, and that alone made most of k=1..8 clean with zero retries.
        # (2) a rarer residual case at k=16 on 1-2 of 16 devices, where the error never appears on
        # the target side's own log at all, consistent with this device's own local LIBFABRIC
        # endpoint setup under EFA driver contention from 16 concurrent endpoint creations on one
        # node, not anything the target needs to agree on. (3) rarer still, one connect() round's
        # descriptor-notif wait itself stalling (observed once, cause unconfirmed; one candidate
        # is CPU contention from the concurrent neuronx-cc recompilation these large buffers
        # intermittently trigger, see "Known limits" / the BIR verification warning). None of
        # these three needs the target to do anything different -- target is just waiting on
        # notifs by name, oblivious to how many times or how this side reconnects -- so the fix
        # for all three is the same: drop this device's remote-agent record with
        # remove_remote_agent() and redo connect() + a fresh priming attempt, up to 3 independent
        # rounds, *each with its own bounded time budget* so one stuck round cannot use up the
        # budget the next round needed.
        last_err = None
        target_descs = None
        for round_idx in range(3):
            round_deadline = min(deadline, time.monotonic() + 20)
            try:
                if round_idx > 0:
                    try:
                        agent.remove_remote_agent(peer)
                    except Exception:  # noqa: BLE001 -- best-effort teardown before retrying
                        pass
                target_descs = connect(round_deadline)
                prime_descs = agent.get_xfer_descs([(raw[0], raw[1], 0)], "VRAM") if mem == "neuron" \
                    else agent.get_xfer_descs([buf])
                for attempt in range(10):
                    try:
                        prime(target_descs, prime_descs, round_deadline)
                        last_err = None
                        break
                    except Exception as e:  # noqa: BLE001 -- retry inside this connection first
                        last_err = e
                        if time.monotonic() > round_deadline:
                            break
                        time.sleep(0.3)
                if last_err is None:
                    break
            except Exception as e:  # noqa: BLE001 -- connect() itself failed this round
                last_err = e
        if last_err is not None:
            raise RuntimeError(f"priming transfer never succeeded after 3 reconnect rounds: {last_err}")

        times = []
        for r in range(reps):
            if mem == "neuron":
                addr, size = raw
                init_descs = agent.get_xfer_descs([(addr, size, 0)], "VRAM")
            else:
                init_descs = agent.get_xfer_descs([buf])
            try:
                # 60s, not 30s: at k=16, 16 processes competing for CPU on one pod can leave the
                # slowest one more than 30s behind the fastest just reaching this line (observed:
                # all 16 devices failing with BrokenBarrierError -- a timeout breaks the barrier
                # for every party, not just the slow one, which is why a single slow device's
                # delay showed up as all 16 devices reporting the same generic message instead of
                # one device showing the real, slower cause).
                barrier.wait(timeout=60)
            except threading.BrokenBarrierError:
                raise RuntimeError("another device in this phase failed before reaching the barrier") from None
            t0 = time.perf_counter()
            handle = agent.initialize_xfer("READ", init_descs, target_descs, peer, f"d{device}r{r}".encode())
            state = agent.transfer(handle)
            if state == "ERR":
                raise RuntimeError(f"post failed rep {r}")
            xfer_deadline = time.monotonic() + 30
            while True:
                state = agent.check_xfer_state(handle)
                if state == "ERR":
                    raise RuntimeError(f"xfer failed rep {r}")
                if state == "DONE":
                    break
                if time.monotonic() > xfer_deadline:
                    raise TimeoutError(f"xfer did not complete within 30s, rep {r}")
            dt = time.perf_counter() - t0
            times.append(dt)
            agent.release_xfer_handle(handle)

        verified = None
        if verify:
            head = buf[:VERIFY_BYTES].cpu() if mem == "neuron" else buf[:VERIFY_BYTES]
            verified = bool((head == VERIFY_PATTERN).all().item())

        result_q.put((device, "times", times, verified))
        agent.remove_remote_agent(peer)
        agent.deregister_memory(reg_descs)
    except Exception as e:  # noqa: BLE001 -- see target_worker's comment
        try:
            barrier.abort()  # release any sibling device still waiting at the barrier
        except Exception:  # noqa: BLE001
            pass
        result_q.put((device, "error", f"initiator device {device}: {type(e).__name__}: {e}"))


def run_phase(mode, devices, target_host, port_base, size_bytes, reps, mem, backend, verify_devices):
    ctx = mp.get_context("fork")
    result_q = ctx.Queue()
    if mode == "target":
        procs = [ctx.Process(target=target_worker, args=(d, port_base + d, size_bytes, reps, mem, backend, result_q))
                 for d in devices]
        # Starting 4+ of these at once intermittently left createXferReq unable to find a
        # backend for some devices' registration later (k=1 and k=2 were reliable; k=4 and up
        # were not), the same shape of problem as nixl_cu12 and torch_neuronx in one process
        # sometimes hanging on import (README.md, "Known limits"): both are concurrent Neuron
        # runtime / nixl backend setup, not the timed transfer this stagger has no effect on, so
        # spacing out STARTUP (not the barrier-synchronized transfer below) costs setup time only.
        for p in procs:
            p.start()
            time.sleep(1.0)
        for p in procs:
            p.join()
        out = {}
        for _ in devices:
            d, status = result_q.get()
            out[d] = status
        failed = {d: s for d, s in out.items() if s != "target_ok"}
        if failed:
            raise SystemExit(f"[ERR] target workers failed: {failed}")
        return out

    barrier = ctx.Barrier(len(devices))
    procs = [ctx.Process(target=initiator_worker,
                          args=(d, target_host, port_base + d, size_bytes, reps, mem, backend, d in verify_devices,
                                barrier, result_q))
             for d in devices]
    for p in procs:
        p.start()
        time.sleep(1.0)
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
        if phase_idx > 0:
            # run_phase() already joins every one of the previous phase's processes before
            # returning, but their exit does not mean the NeuronCore driver has reclaimed their
            # HBM allocations yet: moving straight into the next phase's (possibly larger) buffer
            # allocation hit "NRT_RESOURCE ... Failed to allocate resource" once, on the very
            # first, single-device, zero-concurrency phase of a size step up (1024MiB -> 4096MiB),
            # which is not something port/connection/barrier timing can explain. A couple of
            # seconds between phases, not inside any of them, is what made that reproduce clean.
            time.sleep(2.0)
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
