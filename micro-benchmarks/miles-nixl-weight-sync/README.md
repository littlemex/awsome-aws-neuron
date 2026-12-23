# miles' NIXL weight-sync transport on Trainium: LIBFABRIC, UCX TCP, UCX SRD

Checks whether miles' ([radixark/miles](https://github.com/radixark/miles)) NIXL weight-transfer transport
(`--update-weight-transfer-mode p2p --p2p-transport nixl`) moves a weight-shaped tensor from a trainer process
into a rollout engine's memory on another host over AWS Trainium + EFA, for three NIXL backends: LIBFABRIC
(EFA), UCX with `UCX_TLS=tcp`, and UCX with the EFA SRD transport.

## What runs instead of miles' own GRPO loop, and why

`examples/training/grpo-miles` already runs miles' GRPO loop end to end, but colocated on one device with
`--update-weight-transfer-mode disk-delta` (the only mode the sglang-neuron engine side supports: it reloads
a checkpoint from disk, it is not wired to accept a tensor or RDMA write). Two things block running the real
loop with `--update-weight-transfer-mode p2p --p2p-transport nixl` on Trainium at the pinned commit
(`daa739af0fe31a6f28aa5c503161f274d36e7d85`), reproduced in `../../awsome-aws-neuron-results/miles-nixl/ucx-blocked.log`
(copy under `/Users/akazawt/tmp/miscs/awn-efa48/results/miles-nixl/` for this run):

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
engine would. `write_shard`'s destination is a `RemoteShard` built directly from that info ([`remote_shard.py#L19-L29`](https://github.com/radixark/miles/blob/daa739af0fe31a6f28aa5c503161f274d36e7d85/miles/backends/training_utils/weight_update/protocols/transports/remote_shard.py#L19-L29)
is a plain dataclass, no server round trip needed to construct one), so no miles or sglang code was patched.

## Results

| # | なぜ測ったか | どう測った | 他の選択肢 | 結果 | 関連 |
|---|---|---|---|---|---|
| 1 | miles の NIXL 重み同期が Trainium の LIBFABRIC backend で動くか、本当に重みが相手に届くかを実機で確認するため | awn-efa48 (trn2.48xlarge x2)、`miles.backends.training_utils.weight_update.protocols.transports.nixl.NixlTransport` をイメージから無改造で import、512 MiB の重み相当テンソルを `write_shard` で Neuron HBM 間に書き込み、`rdma statistic show link <dev>/1` を前後で比較、target 側で読み返し | UCX TCP、UCX SRD (下記) | 動いた。`write_shard` 0.1005 秒 (5.342 GB/s)。target の読み返しは書き込んだ 4096 バイト全てが送信パターン (0xA5) と一致 (`nonzero=4096 matches_pattern_0xa5=4096`)。EFA カウンタは initiator の `rdma_write_bytes` と target の `rdma_write_recv_bytes` がどちらも厳密に 536,870,912 バイト (512 MiB) 増え、他のカウンタ (TCP の tx/rx、rdma_read 系) は動かず — EFA の RDMA WRITE だけを通ったことが実機で確認できた | ログ: `/Users/akazawt/tmp/miscs/awn-efa48/results/miles-nixl/libfabric-write_shard.log` |
| 2 | miles が選ぶ既定の NIXL backend (`SGLANG_REMOTE_INSTANCE_NIXL_BACKEND` 既定 `UCX`) が Trainium 向けイメージでそもそも使えるかを確認するため | 同じ image 内で `_create_nixl_agent()` を `SGLANG_REMOTE_INSTANCE_NIXL_BACKEND=UCX` で直接呼ぶ | LIBFABRIC (上記) | 動かなかった。`agent.get_plugin_list()` は `['LIBFABRIC']` のみで `libplugin_UCX.so` がイメージのどこにも無い。miles のコードどおり `ValueError: NIXL has no UCX plugin` で即失敗 | ログ: `ucx-blocked.log` §2 |
| 3 | #2 を UCX が使える NIXL ビルド (`nixl-cu12`) に差し替えれば回避できるかを確認するため | `pip install nixl-cu12==1.5.0` して `nixl-cu13` を外し (nixl の自動選択が torch のビルド時 CUDA バージョンを見て cu13 を要求するため `torch.version.cuda` を一時的に上書き)、同じ `_create_nixl_agent(backend="UCX")` を呼ぶ | 差し替えない (#2 のまま諦める) | 動かなかった、むしろ悪化した。agent 生成時に Python プロセスごと Segfault。CUDA ドライバの無い Trainium ホストで GPU 前提の NIXL ビルドの UCX プラグインを無理に動かすのは安全でないと実機で確認 | ログ: `ucx-blocked.log` §3 |
| 4 | #3 が仮に安全だったとしても、使っている UCX 自体に TCP/SRD の transport が入っているかを確認するため (指示の `ucx_info -d` の代替確認) | `ucx_info` はイメージに無いので `find /usr/lib/x86_64-linux-gnu -iname 'libuct_*'` で UCT transport モジュールを直接確認 | `ucx_info -d` (イメージに無く不可) | `libuct_cma.so` と `libuct_rocm.so` のみで、`libuct_tcp.so` も EFA/SRD 用の UCT モジュールも無い。この image の UCX は NIXL 側のプラグイン以前に TCP も SRD も運べない | ログ: `ucx-blocked.log` §4 |

**結論**: 3 backend のうち実機で動かせたのは (c) LIBFABRIC のみ。(a) UCX TCP と (b) UCX SRD は、miles-neuron イメージ (`776010787911.dkr.ecr.sa-east-1.amazonaws.com/miles-neuron:daa739af`, digest `sha256:4bfdcccb...`) に UCX backend の NIXL プラグインも、TCP/SRD を話せる UCX 本体も入っていないため、同じコードパスでは検証できなかった。UCX を使えるようにするには、この image に対して EFA SRD 対応の UCX を `--with-efa` でソースビルドし、その UCX に対して NIXL の UCX プラグインを合わせてビルドし直す必要があり、今回の作業時間では安全に完了できなかった (pip の代替ビルドは Segfault で頓挫)。

## Run it yourself

```bash
export KUBECONFIG=/tmp/awn48-kube AWS_PROFILE=claude-code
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
