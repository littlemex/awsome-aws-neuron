#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes nixl-weight-transfer-initiator-result.json;
# see ../../examples/common/run_example.py.
#   ./run.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
#   NIXL_WT_WORKLOAD selects which workload both Jobs run: "fanout" (default) -- k devices/EFA
#     interfaces in parallel, k swept over NIXL_WT_CONCURRENCY, aggregate GB/s per size in
#     NIXL_WT_SIZES_MIB; or "tensors" -- one device, one nixl xfer holding every tensor's
#     descriptor vs. one xfer per tensor, for the ~400-tensor set nixl_common.qwen3_8b_like_tensors()
#     builds. NIXL_WT_SIZES_MIB, NIXL_WT_CONCURRENCY, NIXL_WT_REPS, NIXL_WT_MEM (neuron|cpu),
#     NIXL_WT_BACKEND (LIBFABRIC|UCX) override the two Jobs' env (see kubernetes/nixl-weight-transfer.yaml);
#     the defaults run the fanout workload's full sweep over LIBFABRIC/Neuron HBM (see README.md).
#   NIXL_WT_INSTANCE_TYPE, or each of NIXL_WT_NEURON_DEVICES, NIXL_WT_EFA_INTERFACES and
#     NIXL_WT_POD_MEMORY, size the pods for an instance type other than trn2.3xlarge or
#     trn2.48xlarge (see README.md, "Instance sizing"); the default detects the type from a
#     schedulable Trainium node of the current context.
set -euo pipefail
cd "$(dirname "$0")"

kubectl_() {
  local args=(kubectl)
  [ -n "${KUBE_CONTEXT:-}" ] && args+=(--context "$KUBE_CONTEXT")
  [ -n "${NAMESPACE:-}" ] && args+=(--namespace "$NAMESPACE")
  "${args[@]}" "$@"
}

# Each pod asks for the whole Neuron device(s) and EFA interface(s) of its node (aws ec2
# describe-instance-types); see README.md, "Instance sizing" for why the fanout workload's own
# concurrency sweep still runs, capped at whatever the node actually has, on an instance type
# with only one of each.
instance_type=${NIXL_WT_INSTANCE_TYPE:-}
if [ -z "$instance_type" ]; then
  instance_type=$(kubectl_ get nodes -o json | python3 -c '
import json, sys
nodes = json.load(sys.stdin)["items"]
for n in nodes:
    if int(n.get("status", {}).get("allocatable", {}).get("aws.amazon.com/neuron", 0)) > 0:
        print(n["metadata"]["labels"].get("node.kubernetes.io/instance-type", ""))
        break
' 2>/dev/null || true)
fi
case "$instance_type" in
  trn2.3xlarge) devices=1 efa=1 mem=16Gi ;;
  trn2.48xlarge) devices=16 efa=16 mem=96Gi ;;
  *)
    if [ -z "${NIXL_WT_NEURON_DEVICES:-}" ] || [ -z "${NIXL_WT_EFA_INTERFACES:-}" ] || [ -z "${NIXL_WT_POD_MEMORY:-}" ]; then
      echo "[ERROR] could not detect a known Trainium instance type (got '${instance_type:-<none>}');" \
           "set NIXL_WT_INSTANCE_TYPE, or all three of NIXL_WT_NEURON_DEVICES, NIXL_WT_EFA_INTERFACES" \
           "and NIXL_WT_POD_MEMORY yourself (see README.md, \"Instance sizing\")" >&2
      exit 1
    fi
    devices=$NIXL_WT_NEURON_DEVICES efa=$NIXL_WT_EFA_INTERFACES mem=$NIXL_WT_POD_MEMORY
    ;;
esac
export NIXL_WT_NEURON_DEVICES=${NIXL_WT_NEURON_DEVICES:-$devices}
export NIXL_WT_EFA_INTERFACES=${NIXL_WT_EFA_INTERFACES:-$efa}
export NIXL_WT_POD_MEMORY=${NIXL_WT_POD_MEMORY:-$mem}
# The fanout workload's 4096 MiB x 16-device phases, 3 reps, each allocate and move tens of GiB
# of HBM-backed (not pod-memory-backed) buffers; 1800s covers venv setup (once per pod, cached
# after) plus the full default sweep with room for the 1.0s per-device startup stagger
# (fanout_bench.py's own "Known limits" comment) at k=16.
export NIXL_WT_DEADLINE_SECONDS=${NIXL_WT_DEADLINE_SECONDS:-1800}
export NIXL_WT_WORK_SIZE=${NIXL_WT_WORK_SIZE:-8Gi}

exec python3 ../../examples/common/run_example.py \
  --job-file kubernetes/nixl-weight-transfer.yaml --job nixl-weight-transfer-initiator \
  --configmap nixl-weight-transfer-scripts \
  --file target.sh --file initiator.sh --file setup_env.sh --file efa_iface.sh --file hw_counters.sh \
  --file nixl_common.py --file fanout_bench.py --file tensor_bench.py --file result_builder.py \
  --placeholder NIXL_WT_NEURON_DEVICES --placeholder NIXL_WT_EFA_INTERFACES --placeholder NIXL_WT_POD_MEMORY \
  --placeholder NIXL_WT_DEADLINE_SECONDS --placeholder NIXL_WT_WORK_SIZE \
  --pass-env NIXL_WT_WORKLOAD --pass-env NIXL_WT_SIZES_MIB --pass-env NIXL_WT_CONCURRENCY \
  --pass-env NIXL_WT_REPS --pass-env NIXL_WT_MEM --pass-env NIXL_WT_BACKEND \
  --timeout "$NIXL_WT_DEADLINE_SECONDS"
