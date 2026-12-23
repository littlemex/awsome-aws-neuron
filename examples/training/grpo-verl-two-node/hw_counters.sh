#!/usr/bin/env bash
# Prints every hardware counter of one EFA interface's port 1, one "<name> <value>" line each:
#   hw_counters.sh <ibdev>
# nccom_test_result.py takes a before and an after snapshot of this and checks that a byte counter
# (rx_bytes, tx_bytes, rdma_read_bytes, ...) increased, which a run over TCP would not do: the
# counters live under the EFA device's own sysfs port, not the node's default network interface.
set -uo pipefail
dev=$1
for f in /sys/class/infiniband/"$dev"/ports/1/hw_counters/*; do
  [ -f "$f" ] && echo "$(basename "$f") $(cat "$f" 2>/dev/null || echo 0)"
done
