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
| 3 | #2 を UCX が使える NIXL ビルド (`nixl-cu12`) に差し替えれば回避できるかを確認するため (1 回目、`torch.version.cuda` 上書き) | `pip install nixl-cu12==1.5.0` して `nixl-cu13` を外し、nixl の自動選択に cu12 を掴ませるため `torch.version.cuda` を一時的に上書きしてから同じ `_create_nixl_agent(backend="UCX")` を呼ぶ | 上書きしない (#5 の方法) | 動かなかった、むしろ悪化した。agent 生成時に Python プロセスごと Segfault。CUDA ドライバの無い Trainium ホストで GPU 前提の NIXL ビルドの UCX プラグインを無理に動かすのは安全でないと実機で確認 | ログ: `ucx-blocked.log` §3 |
| 4 | #3 が仮に安全だったとしても、使っている UCX 自体に TCP/SRD の transport が入っているかを確認するため (指示の `ucx_info -d` の代替確認、1 回目) | `ucx_info` はイメージに無いので `find /usr/lib/x86_64-linux-gnu -iname 'libuct_*'` で UCT transport モジュールを直接確認 (この時点では nixl-cu13 付属でなく image 標準の libucp/libuct を見ていた) | `ucx_info -d` (イメージに無く不可) | `libuct_cma.so` と `libuct_rocm.so` のみで、`libuct_tcp.so` も EFA/SRD 用の UCT モジュールも無い | ログ: `ucx-blocked.log` §4 |
| 5 | #3 の Segfault の原因が `torch.version.cuda` 上書きだった可能性を調整役の助言で確認するため、上書き無しで `nixl-cu12` を UCX 実行可能な形に入れ直す | `pip install nixl-cu12==1.5.0`→generic `nixl`→`nixl-cu13` だけ外す (CPU 版 torch は `torch.version.cuda is None` なので自動選択が何もしなくても cu12 に落ちる)。`LD_LIBRARY_PATH` に `.nixl_cu12.mesonpy.libs` と `nixl_cu12.libs/ucx` と `/opt/cuda-stubs`、`NIXL_PLUGIN_DIR=nixl_cu12.libs/nixl` を設定 | #3 の上書き方式 | Segfault は消えた。だが `nixl_cu12` のネイティブ拡張と、image の system python で自動 autoload 済みの `torch_neuronx` を同一プロセスで import しようとすると今度は **ハング**(import 順を入れ替えても再現、セグフォルトではなく無限待ち)。`TORCH_DEVICE_BACKEND_AUTOLOAD=0` で torch_neuronx の autoload を止めるとハングは消えるが、今度は `MILES_ACCELERATOR=neuron` 下で miles を import すると `NeuronPlatform.__init__` が存在しない `torch.neuron` を触って `AttributeError`。`MILES_ACCELERATOR` をこのプロセスだけ unset する (NixlTransport 自体は `torch.device("cpu")` だけを使う platform 非依存のコードなので挙動は変わらない) ことで `NixlTransport`/`RemoteShard` の import が通った | ログ: `ucx-tcp-and-srd.log` 冒頭 |
| 6 | #5 の環境で (a) UCX TCP が実際に miles の `write_shard` まで届くかを #1 と同じ 512MiB・読み返し・EFA カウンタで測るため | `UCX_TLS=tcp` で target が agent 登録 (host memory、"VRAM" タグは UCX 自身が CUDA/ROCm 無しでは拒否するため使えないと実機で判明)、initiator の `connect_peer` は成功、`write_shard`→`initialize_xfer` を呼ぶ | LIBFABRIC (#1)、UCX SRD (#7) | 転送までは届かなかった。`connect_peer` (UCX worker 確立) は成功したが、`write_shard` は `NIXL_ERR_NOT_FOUND`(`createXferReq: no potential backend found`)。原因は miles の `NixlTransport.write_shard` が backend を問わず宛先 descriptor を常に `"VRAM"` タグで作る一方、UCX は CUDA/ROCm の無いこの host では memory を `"VRAM"` として登録できない、という **miles 側コードと UCX 側制約の構造的な不一致**。EFA カウンタは前後で完全に一致(1バイトも動かず)、転送が一度も発生しなかったことと整合 | ログ: `ucx-tcp-and-srd.log` §(a) |
| 7 | (b) UCX SRD がそもそも backend として立ち上がるかを同じ環境で確認するため (指示の `ucx_info -d` 相当、2 回目) | `UCX_TLS=srd` で agent 生成を試みる。`ucx_info` が無いので UCX 自身がエラーに添えて返す利用可能 transport 一覧で確認 | UCX TCP (#6)、LIBFABRIC (#1) | agent 生成の時点で失敗。UCX 自身のエラー `transport 'srd' is not available, please use one or more of: cma, mm, posix, self, shm, sm, sysv, tcp` — この UCX ビルドでネットワークを跨げる transport は tcp だけで SRD は無い、と UCX 自身の報告で確定。`nixl_cu12` の UCX には `libuct_ib_efa.so` が同梱されているが、`ibverbs` の EFA provider (`libefa-rdmav34.so`) がイメージに無いため登録に失敗している(`ibv_devinfo` 自体は EFA デバイスを見られるので kernel driver はある) | ログ: `ucx-tcp-and-srd.log` §(b) |

**結論**: 3 backend のうち実機で重みの送信・読み返しまで完了したのは (c) LIBFABRIC のみ。(a) UCX TCP は UCX の接続確立までは実機で到達したが、miles の `NixlTransport` が宛先を常に `"VRAM"` タグで要求するのに対し UCX は CUDA/ROCm の無いこの Trainium ホストでは `"VRAM"` registration 自体を拒否するため、`write_shard` が一度も成功しない(コード上の構造的不一致で、env var や UCX_TLS の調整では直らない)。(b) UCX SRD は UCX 自身が「このビルドに srd transport は無い」と明言しており、agent すら立たない(raw-verbs 側の EFA provider 欠如が濃厚な原因)。

| # | なぜ測ったか | どう測った | 他の選択肢 | 結果 | 関連 |
|---|---|---|---|---|---|
| 8 | ユーザーの見立て「(a) UCX TCP は CUDA IPC に落ちているだけで、shm/tcp を env var で明示すれば直る」を env var だけで本当に直らないか実機で決着させるため | 同じ 2 ノードで target が host tensor を `"VRAM"` タグで登録する構成(#6 と同条件)のまま、`UCX_TLS=tcp,self` / `sm,self,tcp` / `shm,tcp` / `^cuda_ipc,cuda_copy,gdr_copy`(cuda 系を明示除外) / `tcp`+`UCX_MEMTYPE_CACHE=n` の 5 通りを 1 つずつ試す | #6 の `UCX_TLS=tcp` のみ(今回は 5 通りに拡張) | 5 通り全て同一のエラー・同一のソース行 (`ucx_utils.cpp:674` "VRAM memory is detected as host by UCX...") で失敗。env var では直らないことを確定 | ログ: `ucx-env-vars-do-not-fix-it.log` の表 |
| 9 | #8 のエラーが「UCX の transport 選択」由来か「NIXL の VRAM 登録検査」由来かを、ソースの該当行で切り分けるため | `ai-dynamo/nixl` を clone し、実際にインストールされている `nixl-cu12==1.5.0` と一致するタグ `v1.5.0` (commit `1683cf3b7f3d11674c03c5e861cea22339876c96`) の `src/plugins/ucx/ucx_utils.cpp` と `src/core/nixl_agent.cpp` を読む | HEAD(現行開発版)との比較 | `nixlUcxContext::memReg()` ([L647-L682](https://github.com/ai-dynamo/nixl/blob/1683cf3b7f3d11674c03c5e861cea22339876c96/src/plugins/ucx/ucx_utils.cpp#L647-L682)) は `nixl_mem_type == VRAM_SEG` のとき `ucp_mem_map`→`ucp_mem_query` の結果が `UCS_MEMORY_TYPE_HOST` なら無条件でエラー(hint や override 機構は無し。HEAD には後から `ucx_vram_memtype_hint` 相当の仕組みが入っているが 1.5.0 のバイナリには存在しないことも文字列検索で確認)。さらに `nixlAgent::createXferReq()` ([L921-L980](https://github.com/ai-dynamo/nixl/blob/1683cf3b7f3d11674c03c5e861cea22339876c96/src/core/nixl_agent.cpp#L921-L980)) は local/remote 双方が「どの nixl_mem_t で登録されたか」の集合の積を取り、空なら `NIXL_ERR_NOT_FOUND`(L979-980) — これは NIXL core 内で backend 呼び出しより前に終わる処理で、UCX の transport 選択とは無関係。**どちらも UCX が transport を選ぶ前の NIXL 側ゲートであり、UCX_TLS が効く余地が無いことがソースで確定** | ログ: `ucx-env-vars-do-not-fix-it.log` の「Source」節 |
| 10 | #8-9 の結論(「UCX は tcp を選んでいるだけで cuda_ipc には落ちていない」)を積極的な証拠で裏付けるため | miles を介さず nixl-cu12 を直接使い、両側とも `"VRAM"` タグを付けない plain host tensor で `UCX_PROTO_INFO=y`・`UCX_LOG_LEVEL=info` を付けて agent 生成〜protocol table 出力を見る | なし(#8-9 のソース読解のみでも十分だが実ログでも確認) | agent 生成時に出力される protocol table(`rndv`/`am` 等)は全エントリが `tcp/eth0` のみで、`cuda_copy`/`cuda_ipc`/`gdr_copy` を含むレーンは 1 つも出てこない。「CUDA IPC に落ちている」という見立てを支持する証拠は無く、むしろ host memory に対しては素直に TCP が選ばれていることを確認(クロスノードの実転送・EFA カウンタ比較まではこの node 側のバックグラウンドプロセスが `kubectl exec` 越しに想定より早く終了する再現性の低い問題に当たり未完了だが、#9 のソース確定 2 点で結論には影響しない) | ログ: `ucx-env-vars-do-not-fix-it.log` の「Positive evidence」節 |

**追加の結論 (env var での回避可否)**: 直らない。(a) UCX TCP の失敗は UCX の transport 選択の問題ではなく、miles の `NixlTransport` が宛先を常に `"VRAM"` タグとして要求するのに対し、NIXL の UCX plugin (`memReg`) と NIXL core (`createXferReq`) の 2 か所がそれぞれ「host memory を VRAM として登録させない」「登録した nixl_mem_t と要求された nixl_mem_t が一致しないと backend 不在扱いにする」という無条件のゲートを持っていることが原因で、v1.5.0 のソースで確定した。`UCX_TLS`・`UCX_MEMTYPE_CACHE` 等のどの組み合わせでも通らないことを 5 パターン実機で再現。直すには NixlTransport 側(宛先が実際に CUDA/ROCm デバイスでない時は "VRAM" タグを使わない)か NIXL の UCX plugin 側(HEAD にある `ucx_vram_memtype_hint` 相当の override を 1.5.0 に持ち込む)のコード変更が必要で、環境変数では不可能。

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
