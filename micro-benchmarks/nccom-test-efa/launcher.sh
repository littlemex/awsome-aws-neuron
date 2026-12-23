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
# See README.md, "Why 100 iterations": nccom-test's own defaults (20 iterations, 5 warmup) leave
# the smallest sizes and the largest size's busbw a few milliseconds' jitter away from each other
# between runs of the same build; 100 iterations after 20 warmup iterations is the smallest
# multiple that kept three runs within a few percent of each other on trn2.48xlarge.
ITERS=${NCCOM_ITERS:-100}
WARMUP_ITERS=${NCCOM_WARMUP_ITERS:-20}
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
# nccom-test's ranks report their results over HTTP to the launcher by its hostname (the pod name),
# which the cluster DNS does not resolve; tell the worker where it is.
"${SSH[@]}" "$WORKER_HOST" "echo '$POD_IP $(hostname)' >> /etc/hosts" 2>/dev/null \
  || echo "[LAUNCHER] could not add the launcher's hostname to the worker's /etc/hosts"
WORKER_NODE=$("${SSH[@]}" "$WORKER_HOST" 'cat /tmp/node-name' 2>/dev/null || true)

LAUNCHER_IBDEV=$(bash "$HERE/efa_iface.sh" | tr '\n' ' ')
WORKER_IBDEV=$("${SSH[@]}" "$WORKER_HOST" "bash $HERE/efa_iface.sh" 2>/dev/null | tr '\n' ' ' || true)
echo "[LAUNCHER] launcher EFA $LAUNCHER_IBDEV on $LAUNCHER_NODE, worker EFA $WORKER_IBDEV on $WORKER_NODE"

LAUNCHER_BEFORE=$([ -n "$LAUNCHER_IBDEV" ] && bash "$HERE/hw_counters.sh" $LAUNCHER_IBDEV || true)
WORKER_BEFORE=$([ -n "$WORKER_IBDEV" ] && "${SSH[@]}" "$WORKER_HOST" "bash $HERE/hw_counters.sh $WORKER_IBDEV" 2>/dev/null || true)

echo "[LAUNCHER] nccom-test $OP: $WORLD_SIZE rank(s) over 2 nodes, $MINBYTES to $MAXBYTES, $DATATYPE, $ITERS iters ($WARMUP_ITERS warmup)"
# FI_PROVIDER=efa makes libfabric fail outright instead of silently choosing tcp when efa is not
# usable; FI_EFA_ENABLE_SHM_TRANSFER=0 stops it from routing same-node ranks through shared memory
# (not expected with one rank per node here, kept for NCCOM_WORKERS set above 2).
export FI_PROVIDER=efa FI_EFA_ENABLE_SHM_TRANSFER=0
# The container runs as root, and nccom-test calls mpirun, which refuses root without these two.
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export NEURON_RT_ROOT_COMM_ID="${POD_IP}:${PORT}"
nccom-test -r "$WORLD_SIZE" -N 2 -b "$MINBYTES" -e "$MAXBYTES" -f "$STEPFACTOR" -d "$DATATYPE" \
  -n "$ITERS" -w "$WARMUP_ITERS" --check \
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

LAUNCHER_AFTER=$([ -n "$LAUNCHER_IBDEV" ] && bash "$HERE/hw_counters.sh" $LAUNCHER_IBDEV || true)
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
