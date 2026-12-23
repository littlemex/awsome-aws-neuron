#!/usr/bin/env python3
"""Exercises miles' own NixlTransport (the sender side of --update-weight-transfer-mode p2p,
--p2p-transport nixl) writing a weight-shaped tensor into a Neuron HBM buffer on another host, over
one of the three NIXL backends asked for in Issue (c) LIBFABRIC, (a) UCX TCP, (b) UCX SRD.

Why this script exists instead of running miles' real GRPO loop end to end: miles pins
NeuronPlatform.weight_transfer_modes to {"disk-delta"} (miles/platforms/neuron.py at this image's
commit daa739af), so --update-weight-transfer-mode p2p is rejected before any engine starts
(reproduced verbatim in RESULTS.md). This script instead imports miles' real
miles.backends.training_utils.weight_update.protocols.transports.nixl.NixlTransport and calls
connect_peer()/write_shard() exactly as miles' own protocols/p2p.py would, against a target process
that stands in for what an engine's registered weight memory and published transfer_engine_info
would be (miles' real query_remote_shards() talks to a running rollout engine's HTTP API; here the
target process plays that engine's part directly, since sglang-neuron publishes no such API --
also reproduced in RESULTS.md).

Usage:
  python3 weight_sync_probe.py target --port 6000 --backend LIBFABRIC
  python3 weight_sync_probe.py initiator --target-host <ip> --port 6000 --backend LIBFABRIC
"""
import argparse
import base64
import ctypes
import http.server
import json
import os
import socket
import threading
import time
import urllib.request

import torch

from neuron_hbm import slot_address

WEIGHT_NBYTES = 512 * 1024 * 1024  # one miles update-weight-buffer-size bucket (--update-weight-buffer-size default)
VERIFY_PATTERN = 0xA5


def _neuron_tensor(nbytes: int, fill: int | None) -> torch.Tensor:
    t = torch.empty(nbytes, dtype=torch.uint8, device="neuron:0")
    if fill is not None:
        t.fill_(fill)
    torch.neuron.synchronize(torch.neuron.current_device())
    return t


def run_target(port: int, backend: str) -> None:
    os.environ["SGLANG_REMOTE_INSTANCE_NIXL_BACKEND"] = backend
    from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

    agent = nixl_agent(
        f"miles-target-{socket.gethostname()}",
        nixl_agent_config(backends=[backend], sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT),
    )
    if backend not in agent.get_plugin_list():
        raise ValueError(f"NIXL has no {backend} plugin; installed: {agent.get_plugin_list()}")

    weight = _neuron_tensor(WEIGHT_NBYTES, fill=0)  # zero until the initiator writes it
    address, size = slot_address(weight)
    reg_descs = agent.get_reg_descs([(address, size, 0, "")], "VRAM")
    if not agent.register_memory(reg_descs, backends=[backend]):
        raise RuntimeError("VRAM registration failed")
    metadata = base64.b64encode(agent.get_agent_metadata()).decode()

    info = {"agent_metadata": metadata, "gpu_id": 0, "address": address, "nbytes": size}
    state = {"done": False}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(info).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # initiator signals write done, so we know when to read back
            state["done"] = True
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("0.0.0.0", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"[target] serving on :{port}, address=0x{address:x} size={size} backend={backend}", flush=True)

    deadline = time.monotonic() + 600
    while not state["done"] and time.monotonic() < deadline:
        time.sleep(0.2)
    server.shutdown()

    torch.neuron.synchronize(torch.neuron.current_device())
    readback = weight[:4096].cpu()
    nonzero = int((readback != 0).sum())
    matches = int((readback == VERIFY_PATTERN).sum())
    print(
        f"[target] readback first 4096 bytes: nonzero={nonzero} matches_pattern_0x{VERIFY_PATTERN:x}={matches} "
        f"written={state['done']}",
        flush=True,
    )
    agent.deregister_memory(reg_descs)


def run_initiator(target_host: str, port: int, backend: str) -> None:
    os.environ["SGLANG_REMOTE_INSTANCE_NIXL_BACKEND"] = backend
    import sys

    sys.path.insert(0, "/root/miles")
    from miles.backends.training_utils.weight_update.protocols.transports.nixl import NixlTransport
    from miles.backends.training_utils.weight_update.protocols.transports.remote_shard import (
        RemoteShard,
        RemoteWeightLocation,
    )

    with urllib.request.urlopen(f"http://{target_host}:{port}/", timeout=30) as resp:
        info = json.loads(resp.read())

    transport = NixlTransport(write_timeout=120.0)
    transport_peer = transport.connect_peer({"agent_metadata": info["agent_metadata"], "gpu_id": info["gpu_id"]})

    buf = torch.empty(info["nbytes"], dtype=torch.uint8, device="cpu")
    buf.fill_(VERIFY_PATTERN)
    registration = transport.register_tensor(buf)

    remote_shard = RemoteShard(
        cell_id="probe",
        rollout_engine_ind=0,
        rollout_engine_rank=0,
        runner_role="target",
        transport_peer=transport_peer,
        weight_locations_by_name={
            "probe_weight": RemoteWeightLocation(address=info["address"], numel=info["nbytes"], element_size=1)
        },
    )

    start = time.monotonic()
    transport.write_shard(remote_shard, {"probe_weight": buf})
    elapsed = time.monotonic() - start
    print(f"[initiator] write_shard of {info['nbytes']} bytes over {backend}: {elapsed:.4f}s "
          f"({info['nbytes']/elapsed/1e9:.3f} GB/s)", flush=True)

    transport.unregister_tensor(registration)
    urllib.request.urlopen(f"http://{target_host}:{port}/", data=b"done", timeout=10)
    transport.remove_peers()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("target")
    t.add_argument("--port", type=int, default=6000)
    t.add_argument("--backend", default="LIBFABRIC")
    i = sub.add_parser("initiator")
    i.add_argument("--target-host", required=True)
    i.add_argument("--port", type=int, default=6000)
    i.add_argument("--backend", default="LIBFABRIC")
    args = parser.parse_args()
    if args.mode == "target":
        run_target(args.port, args.backend)
    else:
        run_initiator(args.target_host, args.port, args.backend)
