# miles' NIXL weight-sync transport on Trainium: LIBFABRIC, UCX TCP, UCX SRD

Checks whether miles' ([radixark/miles](https://github.com/radixark/miles)) NIXL weight-transfer transport
(`--update-weight-transfer-mode p2p --p2p-transport nixl`) moves a weight-shaped tensor from a trainer process
into a rollout engine's memory on another host over AWS Trainium + EFA, for three NIXL backends: LIBFABRIC
(EFA), UCX with `UCX_TLS=tcp`, and UCX with the EFA SRD transport.

## What runs instead of miles' own GRPO loop, and why

`examples/training/miles` already runs miles' GRPO loop end to end, but colocated on one device with
`--update-weight-transfer-mode disk-delta` (the only mode the sglang-neuron engine side supports: it reloads
a checkpoint from disk, it is not wired to accept a tensor or RDMA write). Two things block running the real
loop with `--update-weight-transfer-mode p2p --p2p-transport nixl` on Trainium at the pinned commit
(`daa739af0fe31a6f28aa5c503161f274d36e7d85`):

1. `NeuronPlatform.weight_transfer_modes = frozenset({"disk-delta"})`
   ([`miles/platforms/neuron.py#L32`](https://github.com/radixark/miles/blob/daa739af0fe31a6f28aa5c503161f274d36e7d85/miles/platforms/neuron.py#L32))
   makes `validate_torchtitan_args` reject `--update-weight-transfer-mode p2p` on Trainium before any process
   starts.
2. Even past that, miles' patched sglang-neuron engine (`docker/neuron_patch/sglang_neuron_weight_sync.patch`)
   only adds the in-place disk reload and `/pull_weights` that disk-delta needs; it has no
   `--sglang-remote-instance-weight-loader-start-seed-via-nixl` endpoint, the one sglang itself exposes for
   CUDA engines to publish their weight memory for a NIXL write
   ([`docs/advanced/p2p-weight-transfer.md`](https://github.com/radixark/miles/blob/daa739af0fe31a6f28aa5c503161f274d36e7d85/docs/advanced/p2p-weight-transfer.md)).

So this directory exercises the one piece that genuinely is backend-selectable and image-testable today: the
sender side, `NixlTransport` ([`miles/backends/training_utils/weight_update/protocols/transports/nixl.py#L87-L102`](https://github.com/radixark/miles/blob/daa739af0fe31a6f28aa5c503161f274d36e7d85/miles/backends/training_utils/weight_update/protocols/transports/nixl.py#L87-L102)
is `_create_nixl_agent`, which reads the backend from `SGLANG_REMOTE_INSTANCE_NIXL_BACKEND`, default `UCX`),
imported unmodified from the image and driven exactly as miles' own `protocols/p2p.py` would: `connect_peer`,
`register_tensor`, `write_shard`. The target process (`weight_sync_probe.py target`) stands in for the part
blocker 2 says sglang-neuron cannot do itself: it registers a Neuron HBM tensor with nixl and publishes its
agent metadata and address over a one-shot HTTP endpoint, instead of over `/get_weights_info` as a real
engine would. `write_shard`'s destination is a `RemoteShard` built directly from that info
([`remote_shard.py#L19-L29`](https://github.com/radixark/miles/blob/daa739af0fe31a6f28aa5c503161f274d36e7d85/miles/backends/training_utils/weight_update/protocols/transports/remote_shard.py#L19-L29)
is a plain dataclass, no server round trip needed to construct one), so no miles or sglang code was patched.

## Results

1. **LIBFABRIC, end to end.** `NixlTransport` imported unmodified from the image, writing a 512 MiB
   weight-shaped tensor to Neuron HBM on the other node with `write_shard`, backend `LIBFABRIC`. It worked:
   `write_shard` took 0.1005 s (5.342 GB/s). The target's read-back matched the 4096-byte send pattern
   (`0xA5`) exactly (`nonzero=4096 matches_pattern_0xa5=4096`). The EFA byte counters (`rdma statistic show
   link <dev>/1`, before/after) on both sides moved by exactly 536,870,912 bytes (512 MiB) on
   `rdma_write_bytes` (initiator) and `rdma_write_recv_bytes` (target); every other counter (TCP tx/rx,
   `rdma_read_*`) stayed flat, confirming the transfer went over EFA RDMA WRITE and nothing else.
2. **UCX, the backend miles defaults to, has no plugin in the image.** Calling `_create_nixl_agent()` with
   `SGLANG_REMOTE_INSTANCE_NIXL_BACKEND=UCX` directly in the same image failed immediately:
   `agent.get_plugin_list()` returns only `['LIBFABRIC']`, and `libplugin_UCX.so` is nowhere in the image. The
   same `ValueError: NIXL has no UCX plugin` that miles' own code would raise.
3. **First attempt to add a UCX-capable NIXL build (`nixl-cu12`) made it worse.** Installing
   `nixl-cu12==1.5.0` and overriding `torch.version.cuda` so NIXL's auto-selection would pick the cu12 build
   caused the whole Python process to segfault at agent creation. Forcing a GPU-targeted NIXL build's UCX
   plugin onto a Trainium host with no CUDA driver is not safe, confirmed on real hardware.
4. **The image's own UCX build has no TCP or SRD transport modules either.** `ucx_info` is not in the image;
   listing the UCT transport modules directly (`find /usr/lib/x86_64-linux-gnu -iname 'libuct_*'`) at this
   point — before installing `nixl-cu12`, still looking at the image's own `libucp`/`libuct` — found only
   `libuct_cma.so` and `libuct_rocm.so`. No `libuct_tcp.so` and no EFA/SRD UCT module.
5. **Retrying `nixl-cu12` without the `torch.version.cuda` override removed the segfault, but hit two more
   blockers in sequence.** Installing `nixl-cu12==1.5.0`, then the generic `nixl` package, then removing only
   `nixl-cu13` (CPU-only torch already reports `torch.version.cuda is None`, so auto-selection falls through
   to cu12 without an override) and setting `LD_LIBRARY_PATH` to include `nixl_cu12`'s own UCX libraries and
   `/opt/cuda-stubs`, plus `NIXL_PLUGIN_DIR`: the segfault was gone, but importing `nixl_cu12`'s native
   extension and the image's auto-loaded `torch_neuronx` in the same process then hung indefinitely (not a
   crash; reproduced with either import order first). Setting `TORCH_DEVICE_BACKEND_AUTOLOAD=0` removed the
   hang, but then importing miles under `MILES_ACCELERATOR=neuron` raised `AttributeError` from
   `NeuronPlatform.__init__` touching a `torch.neuron` attribute that no longer exists once autoload is off.
   Unsetting `MILES_ACCELERATOR` for this process only (`NixlTransport` itself only ever touches
   `torch.device("cpu")`, so this has no effect on what is being tested) let `NixlTransport`/`RemoteShard`
   import cleanly.
6. **With that environment, UCX TCP's connection comes up, but `write_shard` itself fails.** Same 512 MiB
   transfer and EFA-counter comparison as result 1, with `UCX_TLS=tcp`. The target registers its memory with
   UCX's own `"VRAM"` tag (the tag miles' code always uses; UCX itself refuses to register host memory as
   `"VRAM"` without a CUDA/ROCm device, confirmed on real hardware) and `connect_peer` succeeds, but
   `write_shard` → `initialize_xfer` fails with `NIXL_ERR_NOT_FOUND` (`createXferReq: no potential backend
   found`). The root cause is a structural mismatch between miles' code (always requests the `"VRAM"` memory
   tag, regardless of backend) and UCX's own constraint (no `"VRAM"` registration without a CUDA/ROCm
   device on this host) — not a transport-selection problem. The EFA byte counters were identical before and
   after, consistent with the transfer never starting.
7. **UCX SRD does not come up as a transport at all, on this build.** Agent creation with `UCX_TLS=srd` fails
   before anything else; UCX's own error lists the available transports as `cma, mm, posix, self, shm, sm,
   sysv, tcp` — no `srd`. The `nixl_cu12` package does ship `libuct_ib_efa.so`, but the EFA provider
   (`libefa-rdmav34.so`) that `ibverbs` needs is not in the image (`ibv_devinfo` itself can see the EFA
   device, so the kernel driver is present; the userspace provider library is the missing piece).
8. **Five additional `UCX_TLS` combinations were tried for UCX TCP, to settle whether an explicit transport
   list avoids the `"VRAM"` registration error.** With the target still registering memory with the
   `"VRAM"` tag (same setup as result 6): `tcp,self`, `sm,self,tcp`, `shm,tcp`, `^cuda_ipc,cuda_copy,gdr_copy`
   (explicitly excluding the CUDA-only transports), and `tcp` with `UCX_MEMTYPE_CACHE=n`. All five failed with
   the identical error at the identical source line (`ucx_utils.cpp:674`, "VRAM memory is detected as host by
   UCX..."). No `UCX_TLS` combination avoids it.
9. **Reading NIXL's own source at the installed version confirms the error is NIXL/UCX-plugin-level, not a
   transport-selection choice.** `nixl-cu12==1.5.0` matches upstream tag `v1.5.0`
   (commit [`1683cf3b`](https://github.com/ai-dynamo/nixl/tree/1683cf3b7f3d11674c03c5e861cea22339876c96)).
   `nixlUcxContext::memReg()`
   ([`ucx_utils.cpp#L647-L682`](https://github.com/ai-dynamo/nixl/blob/1683cf3b7f3d11674c03c5e861cea22339876c96/src/plugins/ucx/ucx_utils.cpp#L647-L682))
   unconditionally errors when `nixl_mem_type == VRAM_SEG` and `ucp_mem_query` reports `UCS_MEMORY_TYPE_HOST`
   — there is no override hook at this version (the upstream `main` branch has since added one; confirmed
   absent from the installed 1.5.0 binary by searching its strings). `nixlAgent::createXferReq()`
   ([`nixl_agent.cpp#L921-L980`](https://github.com/ai-dynamo/nixl/blob/1683cf3b7f3d11674c03c5e861cea22339876c96/src/core/nixl_agent.cpp#L921-L980))
   then intersects the set of `nixl_mem_t` values the local and remote sides registered with, and returns
   `NIXL_ERR_NOT_FOUND` if the intersection is empty. Both checks run inside NIXL core before UCX is asked to
   pick a transport, so no `UCX_TLS` setting can reach them.
10. **A direct NIXL agent check (no miles code, no `"VRAM"` tag) shows UCX correctly choosing TCP for plain
    host memory**, supporting that result 6's failure is the `"VRAM"`-tag mismatch and not UCX silently
    falling back to a CUDA-only transport: with `UCX_PROTO_INFO=y` and `UCX_LOG_LEVEL=info`, every protocol
    table entry NIXL prints at agent creation (`rndv`, `am`, …) lists only `tcp/eth0`; none list
    `cuda_copy`/`cuda_ipc`/`gdr_copy`. (The cross-node transfer and EFA-counter comparison for this specific
    check were not completed — a background process on one node exited sooner than expected under
    `kubectl exec` — but this does not change the conclusion, which rests on results 6 and 9.)

**Conclusion.** Of the three backends, only LIBFABRIC completes a real weight write and read-back on this
hardware. UCX TCP reaches a live connection but never completes a transfer: miles' `NixlTransport` always
tags its destination memory `"VRAM"`, and NIXL's UCX plugin and NIXL core both unconditionally refuse that
tag for host memory with no CUDA/ROCm device present — a code-level mismatch between miles and this NIXL
version, not something any `UCX_TLS` setting changes. UCX SRD does not come up as a transport at all on this
UCX build (most likely cause: the image has EFA's kernel driver but not its userspace `ibverbs` provider).
Fixing UCX TCP would need a code change on one of two sides: miles' `NixlTransport` would need to stop
requesting the `"VRAM"` tag when the destination is not actually a CUDA/ROCm device, or NIXL's UCX plugin
would need the host-memory override hook that exists on its upstream `main` branch backported to the
installed 1.5.0 line. Neither is a configuration or environment-variable fix.

## Run it yourself

```bash
export KUBECONFIG=/path/to/your/kubeconfig
kubectl create namespace miles-nixl --dry-run=client -o yaml | kubectl apply -f -
# apply the two Pods (nodeSelector pinned to each trn2.48xlarge node, 1 aws.amazon.com/neuron + 1 vpc.amazonaws.com/efa each)
kubectl cp weight_sync_probe.py miles-nixl/miles-nixl-target:/root/weight_sync_probe.py
kubectl cp neuron_hbm.py miles-nixl/miles-nixl-target:/root/neuron_hbm.py
kubectl cp weight_sync_probe.py miles-nixl/miles-nixl-initiator:/root/weight_sync_probe.py
kubectl cp neuron_hbm.py miles-nixl/miles-nixl-initiator:/root/neuron_hbm.py
TARGET_IP=$(kubectl get pod miles-nixl-target -n miles-nixl -o jsonpath='{.status.podIP}')
kubectl exec -n miles-nixl miles-nixl-target -- bash -c \
  "cd /root && nohup python3 weight_sync_probe.py target --port 6000 --backend LIBFABRIC > target.log 2>&1 &"
kubectl exec -n miles-nixl miles-nixl-initiator -- bash -c \
  "cd /root && python3 weight_sync_probe.py initiator --target-host $TARGET_IP --port 6000 --backend LIBFABRIC"
```

Swap `--backend LIBFABRIC` for `--backend UCX` (with `UCX_TLS` set in the Pod's environment) to reproduce
results 6-8; `weight_sync_probe_ucx.py` runs the UCX-specific checks (results 2-5, 7, 9-10) directly, without
the two-Pod setup, since those fail or succeed inside a single process.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Containers | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-24 | 2.34.0 | trn2.48xlarge, 2 nodes, Capacity Block | Amazon EKS 1.36 | miles' own Trainium image at commit `daa739af0fe31a6f28aa5c503161f274d36e7d85` | LIBFABRIC backend completes a real 512 MiB weight write and read-back over EFA; UCX TCP and UCX SRD do not, for the reasons in Results | this PR |
