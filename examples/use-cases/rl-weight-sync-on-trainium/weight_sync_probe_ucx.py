#!/usr/bin/env python3
"""Same check as weight_sync_probe.py (miles' real NixlTransport.write_shard, unmodified, imported
from /root/miles) but for the UCX backend, run from a separate CPU-only venv instead of the image's
system python: the image's own torch build reports CUDA 13 (nixl_meta_utils.detect_cuda_major()
reads that off disk), so the generic `nixl` meta package always resolves to nixl_cu13, whose wheel
ships no UCX plugin at all (see ucx-blocked.log). A CPU-only torch build reports no CUDA, so the
same meta package's "no CUDA detected" fallback (nixl_cu13, then nixl_cu12, then nixl_rocm) picks
nixl_cu12 on its own once nixl_cu13 is simply not installed in this venv -- no monkeypatching of
torch.version.cuda needed, and none is done here (an earlier attempt that did patch it segfaulted;
see ucx-blocked.log #3). nixl_cu12's own bundled UCX ships uct modules for cma/cuda/ib/ib_efa/
ib_mlx5 (`nixl_cu12.libs/ucx/libuct_*.so`); whether it has one for plain TCP or only ib/efa decides
whether --backend UCX / UCX_TLS=tcp is actually reachable here, which this script's --backend UCX
run (with UCX_TLS from the environment) tests directly rather than assuming.

The target's registered memory is host DRAM (torch CPU tensor), not Neuron HBM: this venv has no
torch_neuronx, and NixlTransport.write_shard always tags its destination descriptor "VRAM"
regardless of backend (miles/backends/training_utils/weight_update/protocols/transports/nixl.py),
so the target registers its DRAM buffer under that same tag to match, as the LIBFABRIC run did
with a real Neuron HBM buffer. This is weaker evidence for "reached the model the engine would
serve" than the LIBFABRIC/Neuron-HBM run, and is called out as such in the results table.

Usage:
  python3 weight_sync_probe_ucx.py target --port 6000
  UCX_TLS=tcp python3 weight_sync_probe_ucx.py initiator --target-host <ip> --port 6000
"""
import argparse
import base64
import http.server
import json
import threading
import time
import urllib.request

import torch

WEIGHT_NBYTES = 512 * 1024 * 1024
VERIFY_PATTERN = 0xA5


def _use_nixl_cu12() -> None:
    """Make `from nixl._api import ...` (both here and inside miles' own nixl.py) resolve to the
    nixl-cu12 wheel's UCX-capable build, run from this image's system python (which has every other
    miles dependency already installed, unlike a from-scratch venv). The generic `nixl` meta
    package can't be used for this directly: it reads torch's build CUDA version off disk
    (nixl_meta_utils.detect_cuda_major()) and this image's torch reports CUDA 13, so it always
    resolves to nixl-cu13, whose wheel has no UCX plugin at all (see ucx-blocked.log). Earlier
    monkey-patching torch.version.cuda to force cu12 through that selector segfaulted; this instead
    makes nixl-cu12 answer for the "nixl" import directly, without touching torch at all.
    """
    import sys

    sys.path.insert(0, "/opt/venv/lib/python3.14/site-packages")
    import nixl_cu12
    import nixl_cu12._api as _api

    sys.modules["nixl"] = nixl_cu12
    sys.modules["nixl._api"] = _api


def run_target(port: int) -> None:
    _use_nixl_cu12()
    from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

    agent = nixl_agent(
        "miles-target-ucx",
        nixl_agent_config(backends=["UCX"], sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT),
    )
    if "UCX" not in agent.get_plugin_list():
        raise ValueError(f"NIXL has no UCX plugin; installed: {agent.get_plugin_list()}")

    buf = torch.zeros(WEIGHT_NBYTES, dtype=torch.uint8)
    address = buf.data_ptr()
    # UCX has no Neuron/CUDA-less VRAM path (nixl_agent.cpp: "VRAM memory is detected as host by UCX" when the
    # registered pointer is tagged VRAM but UCX finds no CUDA/ROCm context): register as plain host memory. miles'
    # own NixlTransport.write_shard always tags the destination xfer descriptor "VRAM" regardless of backend
    # (nixl.py), so the write below still targets this address through that tag; this registration call only needs
    # to succeed on the receiving side.
    reg_descs = agent.register_memory(buf)
    metadata = base64.b64encode(agent.get_agent_metadata()).decode()

    info = {"agent_metadata": metadata, "gpu_id": 0, "address": address, "nbytes": WEIGHT_NBYTES}
    state = {"done": False}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(info).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            state["done"] = True
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("0.0.0.0", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"[target] serving on :{port}, address=0x{address:x} size={WEIGHT_NBYTES} backend=UCX", flush=True)

    deadline = time.monotonic() + 600
    while not state["done"] and time.monotonic() < deadline:
        time.sleep(0.2)
    server.shutdown()

    readback = buf[:4096]
    nonzero = int((readback != 0).sum())
    matches = int((readback == VERIFY_PATTERN).sum())
    print(
        f"[target] readback first 4096 bytes: nonzero={nonzero} matches_pattern_0x{VERIFY_PATTERN:x}={matches} "
        f"written={state['done']}",
        flush=True,
    )
    agent.deregister_memory(reg_descs)


def run_initiator(target_host: str, port: int) -> None:
    import os
    import sys

    # importing miles reaches miles.platforms, which (MILES_ACCELERATOR=neuron, set by this image's Dockerfile)
    # touches torch.neuron at import time; torch.neuron only exists once torch_neuronx has autoloaded, and
    # autoloading it in the same process as nixl-cu12's native extension deadlocks (reproduced both import orders;
    # see ucx-blocked.log #5). NixlTransport itself is platform-agnostic (plain torch.device("cpu")), so dropping
    # MILES_ACCELERATOR for this process only skips that unrelated side effect without changing anything
    # NixlTransport does.
    os.environ.pop("MILES_ACCELERATOR", None)
    sys.path.insert(0, "/root/miles")
    os.environ["SGLANG_REMOTE_INSTANCE_NIXL_BACKEND"] = "UCX"
    _use_nixl_cu12()
    from miles.backends.training_utils.weight_update.protocols.transports.nixl import NixlTransport
    from miles.backends.training_utils.weight_update.protocols.transports.remote_shard import (
        RemoteShard,
        RemoteWeightLocation,
    )

    with urllib.request.urlopen(f"http://{target_host}:{port}/", timeout=30) as resp:
        info = json.loads(resp.read())

    transport = NixlTransport(write_timeout=120.0)
    transport_peer = transport.connect_peer({"agent_metadata": info["agent_metadata"], "gpu_id": info["gpu_id"]})

    buf = torch.empty(info["nbytes"], dtype=torch.uint8)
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
    print(
        f"[initiator] write_shard of {info['nbytes']} bytes over UCX (UCX_TLS={os.environ.get('UCX_TLS', '<default>')}): "
        f"{elapsed:.4f}s ({info['nbytes']/elapsed/1e9:.3f} GB/s)",
        flush=True,
    )

    transport.unregister_tensor(registration)
    urllib.request.urlopen(f"http://{target_host}:{port}/", data=b"done", timeout=10)
    transport.remove_peers()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("target")
    t.add_argument("--port", type=int, default=6000)
    i = sub.add_parser("initiator")
    i.add_argument("--target-host", required=True)
    i.add_argument("--port", type=int, default=6000)
    args = parser.parse_args()
    if args.mode == "target":
        run_target(args.port)
    else:
        run_initiator(args.target_host, args.port)
