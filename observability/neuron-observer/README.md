# Neuron Observer with in-cluster Prometheus and Grafana on Amazon EKS

[Neuron Observer](https://awsdocs-neuron.readthedocs-hosted.com/) is the Neuron SDK's node daemon that reports device, NeuronCore, memory, EFA and host metrics in Prometheus format. It ships in the Neuron Helm chart (`oci://public.ecr.aws/neuron/neuron-helm-chart`) together with three Grafana dashboards. This directory turns it on in the `neuron` release that [`architectures/amazon-eks`](../../architectures/amazon-eks/) installs, and shows its metrics on the in-cluster Prometheus and Grafana of [awslabs/awsome-distributed-ai](https://github.com/awslabs/awsome-distributed-ai).

The Prometheus and Grafana install is not copied here. It is used as published upstream, pinned to a commit; this directory holds only the Neuron-specific part:

| File | Purpose |
|---|---|
| `observer-values.yaml` | Helm values that enable the Observer and turn off its PodMonitor and dashboard ConfigMaps, which need the Prometheus Operator CRDs and a Grafana sidecar that the in-cluster install does not have |
| `observer-service.yaml` | A headless Service in front of the Observer pods, labelled so that the in-cluster Prometheus discovers it |
| `dashboards/rl-grpo.json` | The "RL (GRPO) on Trainium" dashboard: the `rl_*` step metrics that [`grpo-pytorch`](../../examples/training/grpo-pytorch/) and [`grpo-trl`](../../examples/training/grpo-trl/) push to the Pushgateway, above NeuronCore utilization and device memory. `grpo-trl` pushes no generation time, training time or throughput, so those three panels stay empty for it (#27); `grpo-miles` pushes nothing |
| `dashboards/gen_rl_dashboard.py` | Writes `dashboards/rl-grpo.json`; edit this and run it instead of editing the JSON |

## Prerequisites

- A cluster from [`architectures/amazon-eks`](../../architectures/amazon-eks/) with at least one Neuron node group, and therefore the `neuron` Helm release in `kube-system`.
- `kubectl`, Helm 3.8 or later, `git` and Python 3.9 or later on the machine you run this from.

## Install

Set the kubectl context of the cluster first:

```bash
export KUBE_CONTEXT=$(kubectl config current-context)
export OWNER=neuron-observer-demo
```

Enable the Observer in the existing release. `--reuse-values` keeps the device plugin settings that the node group stack installed:

```bash
helm --kube-context "$KUBE_CONTEXT" upgrade neuron oci://public.ecr.aws/neuron/neuron-helm-chart \
  --version 1.12.0 --namespace kube-system --reuse-values -f observer-values.yaml --wait --timeout 5m
kubectl --context "$KUBE_CONTEXT" apply -f observer-service.yaml
kubectl --context "$KUBE_CONTEXT" -n neuron-observer get pods,endpointslices
```

Install Prometheus and Grafana from awsome-distributed-ai and provision the chart's three Neuron dashboards and this directory's RL dashboard. Run the commands from this directory. The in-cluster install is proposed upstream in [awslabs/awsome-distributed-ai#1345](https://github.com/awslabs/awsome-distributed-ai/pull/1345) and is not merged yet; the commit below is that pull request's head, the one this directory was verified with:

```bash
export AWSOME_COMMIT=2784e43b1f6b2c827afb1b6537784852bd26b1eb
git clone --no-checkout https://github.com/awslabs/awsome-distributed-ai.git awsome-distributed-ai
git -C awsome-distributed-ai fetch origin "$AWSOME_COMMIT"
git -C awsome-distributed-ai checkout "$AWSOME_COMMIT"
helm pull oci://public.ecr.aws/neuron/neuron-helm-chart --version 1.12.0 --untar --untardir neuron-chart
export DASHBOARDS=neuron-chart/neuron-helm-chart/files/observer/grafana
export MONITORING_DIR=awsome-distributed-ai/observability/prometheus-grafana/eks-in-cluster
python3 "$MONITORING_DIR/install.py" apply --context "$KUBE_CONTEXT" --owner "$OWNER" \
  --namespace in-cluster-monitoring --scrape-namespace neuron-observer --node-selector role=system \
  --dashboard "$DASHBOARDS/neuron-cluster-overview.json" \
  --dashboard "$DASHBOARDS/neuron-device-health.json" \
  --dashboard "$DASHBOARDS/neuron-node-diagnostics.json" \
  --dashboard dashboards/rl-grpo.json
python3 "$MONITORING_DIR/install.py" check --context "$KUBE_CONTEXT" --namespace in-cluster-monitoring
```

`check` lists one `labelled-services` target per Neuron node, on port 7001, as `up`.

## Open Grafana

```bash
python3 "$MONITORING_DIR/install.py" check --context "$KUBE_CONTEXT" --namespace in-cluster-monitoring --show-password | grep password
kubectl --context "$KUBE_CONTEXT" -n in-cluster-monitoring port-forward service/grafana 3000:80
```

Open `http://localhost:3000/`, sign in as `admin`, and open "Neuron Cluster Overview", "Neuron Device Health", "Neuron Node Diagnostics", or "RL (GRPO) on Trainium" while a GRPO example runs. The dashboards' "Scrape Job" variable shows `labelled-services`, the job name of the in-cluster Prometheus.

## Remove

```bash
python3 "$MONITORING_DIR/install.py" delete --context "$KUBE_CONTEXT" --owner "$OWNER" --namespace in-cluster-monitoring
kubectl --context "$KUBE_CONTEXT" delete -f observer-service.yaml
helm --kube-context "$KUBE_CONTEXT" upgrade neuron oci://public.ecr.aws/neuron/neuron-helm-chart \
  --version 1.12.0 --namespace kube-system --reuse-values --set observer.enabled=false --wait
```

## Known limits

- Neuron Observer 0.3.0 is a beta release of the Neuron SDK.
- The daemon runs with `hostNetwork`, so the Service's endpoints are node IP addresses.
- The dashboards count physical NeuronCores: a trn2.3xlarge shows 8, while the device plugin advertises 4 logical cores (`aws.amazon.com/neuroncore`) at the default logical NeuronCore configuration of 2.
- The upstream in-cluster Prometheus keeps 24 hours of data on an `emptyDir`; see its README for retention.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Helm chart | Upstream awsome-distributed-ai | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-12 | 2.34.0 (Observer 0.3.0) | trn2.3xlarge, Spot, 1 node | Amazon EKS 1.36 | neuron-helm-chart 1.12.0 | `2784e43` | #2 |
