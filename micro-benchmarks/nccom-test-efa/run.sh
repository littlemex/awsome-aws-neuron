#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes nccom-test-efa-launcher-result.json;
# see ../../examples/common/run_example.py.
#   ./run.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
#   NCCOM_OP, NCCOM_WORKERS, NCCOM_MINBYTES, NCCOM_MAXBYTES, NCCOM_STEPFACTOR, NCCOM_DATATYPE,
#     NCCOM_ITERS, NCCOM_WARMUP_ITERS override the nccom-test invocation (see
#     kubernetes/nccom-test-efa.yaml); the defaults run one all-reduce rank per node, 1 KiB to
#     1 GiB, fp32, 100 timed iterations after 20 warmup iterations (see README.md, "Why 100
#     iterations").
#   NCCOM_INSTANCE_TYPE, or each of NCCOM_NEURON_DEVICES, NCCOM_EFA_INTERFACES, NCCOM_POD_MEMORY
#     and NCCOM_WORKERS_DEFAULT, size the pods for an instance type other than trn2.3xlarge or
#     trn2.48xlarge (see README.md, "Instance sizing"); the default detects the type from a
#     schedulable Trainium node of the current context.
set -euo pipefail
cd "$(dirname "$0")"

# A fresh SSH keypair for this run only: it authorizes the launcher pod to reach the worker pod's
# sshd for the lifetime of this Job, and nothing else. The Secret that carries it is deleted with
# every other object of the manifest when run_example.py starts and ends (see README.md).
key_dir=$(mktemp -d)
trap 'rm -rf "$key_dir"' EXIT
ssh-keygen -q -t ed25519 -N "" -C nccom-test-efa -f "$key_dir/id_ed25519"
export NCCOM_TEST_SSH_PRIVATE_KEY_B64 NCCOM_TEST_SSH_PUBLIC_KEY_B64
NCCOM_TEST_SSH_PRIVATE_KEY_B64=$(base64 <"$key_dir/id_ed25519" | tr -d '\n')
NCCOM_TEST_SSH_PUBLIC_KEY_B64=$(base64 <"$key_dir/id_ed25519.pub" | tr -d '\n')

kubectl_() {
  local args=(kubectl)
  [ -n "${KUBE_CONTEXT:-}" ] && args+=(--context "$KUBE_CONTEXT")
  [ -n "${NAMESPACE:-}" ] && args+=(--namespace "$NAMESPACE")
  "${args[@]}" "$@"
}

# Each pod asks for the whole Neuron device(s) and EFA interface(s) of its node; a trn2.3xlarge
# has one of each and a trn2.48xlarge has sixteen (aws ec2 describe-instance-types). Detect the
# type from a schedulable Trainium node unless NCCOM_INSTANCE_TYPE, or the four settings below
# directly, are already set. A Trainium node advertises aws.amazon.com/neuron as an allocatable
# resource (the EFA/Neuron device plugins set it on node status, not as a node label), so the
# node is picked from that, not from a label selector.
instance_type=${NCCOM_INSTANCE_TYPE:-}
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
  trn2.3xlarge) devices=1 efa=1 mem=2Gi workers=2 ;;
  trn2.48xlarge) devices=16 efa=16 mem=256Gi workers=128 ;;
  *)
    if [ -z "${NCCOM_NEURON_DEVICES:-}" ] || [ -z "${NCCOM_EFA_INTERFACES:-}" ] \
       || [ -z "${NCCOM_POD_MEMORY:-}" ] || [ -z "${NCCOM_WORKERS_DEFAULT:-}" ]; then
      echo "[ERROR] could not detect a known Trainium instance type (got '${instance_type:-<none>}');" \
           "set NCCOM_INSTANCE_TYPE, or all four of NCCOM_NEURON_DEVICES, NCCOM_EFA_INTERFACES," \
           "NCCOM_POD_MEMORY and NCCOM_WORKERS_DEFAULT yourself (see README.md, \"Instance sizing\")" >&2
      exit 1
    fi
    devices=$NCCOM_NEURON_DEVICES efa=$NCCOM_EFA_INTERFACES mem=$NCCOM_POD_MEMORY workers=$NCCOM_WORKERS_DEFAULT
    ;;
esac
export NCCOM_NEURON_DEVICES=${NCCOM_NEURON_DEVICES:-$devices}
export NCCOM_EFA_INTERFACES=${NCCOM_EFA_INTERFACES:-$efa}
export NCCOM_POD_MEMORY=${NCCOM_POD_MEMORY:-$mem}
export NCCOM_WORKERS_DEFAULT=${NCCOM_WORKERS_DEFAULT:-$workers}

exec python3 ../../examples/common/run_example.py \
  --job-file kubernetes/nccom-test-efa.yaml --job nccom-test-efa-launcher --configmap nccom-test-efa-scripts \
  --file launcher.sh --file worker.sh --file efa_iface.sh --file hw_counters.sh --file nccom_test_result.py \
  --placeholder NCCOM_TEST_SSH_PRIVATE_KEY_B64 --placeholder NCCOM_TEST_SSH_PUBLIC_KEY_B64 \
  --placeholder NCCOM_NEURON_DEVICES --placeholder NCCOM_EFA_INTERFACES --placeholder NCCOM_POD_MEMORY \
  --placeholder NCCOM_WORKERS_DEFAULT \
  --pass-env NCCOM_OP --pass-env NCCOM_WORKERS --pass-env NCCOM_MINBYTES --pass-env NCCOM_MAXBYTES \
  --pass-env NCCOM_STEPFACTOR --pass-env NCCOM_DATATYPE --pass-env NCCOM_ITERS --pass-env NCCOM_WARMUP_ITERS \
  --timeout 1800
