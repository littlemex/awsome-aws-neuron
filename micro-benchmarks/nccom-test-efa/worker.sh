#!/usr/bin/env bash
# The worker pod's entry point: starts sshd with the run's public key authorized, then waits for
# the launcher to signal that it is done (by touching /tmp/nccom-test-done over the same SSH
# connection) or for NCCOM_TEST_WORKER_TIMEOUT seconds, whichever comes first. This pod prints no
# "[RESULT]" line; the launcher Job's pod carries the evidence (see README.md and run_example.py's
# "a Service and two Jobs" manifest shape).
set -uo pipefail

mkdir -p ~/.ssh /var/run/sshd
install -m 600 /etc/nccom-test-ssh/id_ed25519.pub ~/.ssh/authorized_keys
ssh-keygen -A >/dev/null 2>&1
# mpirun starts the remote rank over SSH, and an SSH session does not inherit the container's
# environment (PATH, LD_LIBRARY_PATH of the Neuron and EFA libraries, the pod's NODE_NAME). Hand the
# container's environment to every session through ~/.ssh/environment, and record the node name.
env | grep -E '^[A-Za-z_][A-Za-z0-9_]*=' | grep -vE '^(HOME|PWD|SHLVL|_|HOSTNAME|TERM)=' > ~/.ssh/environment
echo "FI_PROVIDER=efa" >> ~/.ssh/environment
echo "FI_EFA_ENABLE_SHM_TRANSFER=0" >> ~/.ssh/environment
echo "$NODE_NAME" > /tmp/node-name
/usr/sbin/sshd -D -o PermitUserEnvironment=yes &
sshd_pid=$!
echo "[WORKER] sshd started (pid $sshd_pid) on $NODE_NAME; waiting up to ${NCCOM_TEST_WORKER_TIMEOUT:-1700}s for the launcher"

deadline=$((SECONDS + ${NCCOM_TEST_WORKER_TIMEOUT:-1700}))
while [ ! -f /tmp/nccom-test-done ] && [ "$SECONDS" -lt "$deadline" ]; do
  sleep 5
done

if [ -f /tmp/nccom-test-done ]; then
  echo "[WORKER] the launcher signaled done; exiting 0"
  status=0
else
  echo "[WORKER] timed out waiting for the launcher; exiting 1"
  status=1
fi
kill "$sshd_pid" 2>/dev/null
exit "$status"
