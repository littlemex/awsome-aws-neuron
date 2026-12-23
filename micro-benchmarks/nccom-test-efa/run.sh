#!/usr/bin/env bash
# Runs this example on the current kubectl context and writes nccom-test-efa-launcher-result.json;
# see ../../examples/common/run_example.py.
#   ./run.sh
#   KUBE_CONTEXT, NAMESPACE, RESULT_DIR, KEEP=1 and ALLOW_DIRTY=1 are optional
#   NCCOM_OP, NCCOM_WORKERS, NCCOM_MINBYTES, NCCOM_MAXBYTES, NCCOM_STEPFACTOR, NCCOM_DATATYPE
#     override the nccom-test invocation (see kubernetes/nccom-test-efa.yaml); the defaults run
#     one all-reduce rank per node, 1 KiB to 1 GiB, fp32.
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

exec python3 ../../examples/common/run_example.py \
  --job-file kubernetes/nccom-test-efa.yaml --job nccom-test-efa-launcher --configmap nccom-test-efa-scripts \
  --file launcher.sh --file worker.sh --file efa_iface.sh --file hw_counters.sh --file nccom_test_result.py \
  --placeholder NCCOM_TEST_SSH_PRIVATE_KEY_B64 --placeholder NCCOM_TEST_SSH_PUBLIC_KEY_B64 \
  --pass-env NCCOM_OP --pass-env NCCOM_WORKERS --pass-env NCCOM_MINBYTES --pass-env NCCOM_MAXBYTES \
  --pass-env NCCOM_STEPFACTOR --pass-env NCCOM_DATATYPE \
  --timeout 1800
