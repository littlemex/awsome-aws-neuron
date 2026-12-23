#!/usr/bin/env bash
# The launcher pod's entry point (nccom-test's rank-0 host): waits for the worker pod's sshd,
# reads the EFA interface and hardware counters on both pods, runs nccom-test in mpi mode over the
# two pods, signals the worker to exit, and writes the result file for ../../examples/common/result_line.py.
# See README.md for why mpi mode (nccom-test's only multi-node launch mode besides Slurm) and why
# counters, not the collective's own exit code alone, are what shows EFA carried the traffic.
set -uo pipefail

WORKER_HOST=${NCCOM_WORKER_HOST:-nccom-test-efa-worker}
WORLD_SIZE=${NCCOM_WORKERS:-2}
OP=${NCCOM_OP:-allr}
MINBYTES=${NCCOM_MINBYTES:-1K}
MAXBYTES=${NCCOM_MAXBYTES:-1G}
STEPFACTOR=${NCCOM_STEPFACTOR:-8}
DATATYPE=${NCCOM_DATATYPE:-fp32}
PORT=${NCCOM_ROOT_COMM_PORT:-45654}
WORK=/work
HERE=/opt/nccom

mkdir -p ~/.ssh "$WORK"
install -m 600 /etc/nccom-test-ssh/id_ed25519 ~/.ssh/id_ed25519
SSH=(ssh -i ~/.ssh/id_ed25519 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5)

echo "[LAUNCHER] waiting for $WORKER_HOST to accept SSH"
deadline=$((SECONDS + 300))
until "${SSH[@]}" "$WORKER_HOST" true 2>/dev/null; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "[LAUNCHER] $WORKER_HOST did not accept SSH within 300s; continuing so nccom-test's own error is recorded"
    break
  fi
  sleep 5
done

LAUNCHER_NODE=${NODE_NAME:-}
WORKER_NODE=$("${SSH[@]}" "$WORKER_HOST" 'cat /tmp/node-name' 2>/dev/null || true)

LAUNCHER_IBDEV=$(bash "$HERE/efa_iface.sh" | head -1)
WORKER_IBDEV=$("${SSH[@]}" "$WORKER_HOST" "bash $HERE/efa_iface.sh" 2>/dev/null | head -1 || true)
echo "[LAUNCHER] launcher EFA $LAUNCHER_IBDEV on $LAUNCHER_NODE, worker EFA $WORKER_IBDEV on $WORKER_NODE"

LAUNCHER_BEFORE=$([ -n "$LAUNCHER_IBDEV" ] && bash "$HERE/hw_counters.sh" "$LAUNCHER_IBDEV" || true)
WORKER_BEFORE=$([ -n "$WORKER_IBDEV" ] && "${SSH[@]}" "$WORKER_HOST" "bash $HERE/hw_counters.sh $WORKER_IBDEV" 2>/dev/null || true)

echo "[LAUNCHER] nccom-test $OP: $WORLD_SIZE rank(s) over 2 nodes, $MINBYTES to $MAXBYTES, $DATATYPE"
# FI_PROVIDER=efa makes libfabric fail outright instead of silently choosing tcp when efa is not
# usable; FI_EFA_ENABLE_SHM_TRANSFER=0 stops it from routing same-node ranks through shared memory
# (not expected with one rank per node here, kept for NCCOM_WORKERS set above 2).
export FI_PROVIDER=efa FI_EFA_ENABLE_SHM_TRANSFER=0
export NEURON_RT_ROOT_COMM_ID="${POD_IP}:${PORT}"
nccom-test -r "$WORLD_SIZE" -N 2 -b "$MINBYTES" -e "$MAXBYTES" -f "$STEPFACTOR" -d "$DATATYPE" --check \
  --hosts 127.0.0.1 "$WORKER_HOST" --report-to-json-file "$WORK/nccom-test.json" "$OP" \
  >"$WORK/nccom-test.log" 2>&1
status=$?
cat "$WORK/nccom-test.log"
if [ "$status" -ne 0 ]; then
  # nccom-test keeps the reason of a failed size in its own log files; print them, since they are
  # gone with the pod.
  for f in $(ls -t /tmp/nccom_test_log_*.log 2>/dev/null | head -2); do
    echo "===== $f"; tail -60 "$f"
  done
fi

LAUNCHER_AFTER=$([ -n "$LAUNCHER_IBDEV" ] && bash "$HERE/hw_counters.sh" "$LAUNCHER_IBDEV" || true)
WORKER_AFTER=$([ -n "$WORKER_IBDEV" ] && "${SSH[@]}" "$WORKER_HOST" "bash $HERE/hw_counters.sh $WORKER_IBDEV" 2>/dev/null || true)

"${SSH[@]}" "$WORKER_HOST" 'touch /tmp/nccom-test-done' 2>/dev/null \
  || echo "[LAUNCHER] could not signal the worker over SSH; it will time out on its own"

python3 "$HERE/nccom_test_result.py" \
  --status "$status" --raw-json "$WORK/nccom-test.json" \
  --launcher-before "$LAUNCHER_BEFORE" --launcher-after "$LAUNCHER_AFTER" \
  --worker-before "$WORKER_BEFORE" --worker-after "$WORKER_AFTER" \
  --launcher-node "$LAUNCHER_NODE" --worker-node "$WORKER_NODE" \
  --op "$OP" --world-size "$WORLD_SIZE" \
  --out "$WORK/result.json"
python3 "$HERE/result_line.py" "$WORK/result.json" "$HERE"
echo "[LAUNCHER] exit $status"
exit "$status"
