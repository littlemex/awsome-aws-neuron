#!/usr/bin/env bash
# Prints the hardware counters of the given EFA interfaces' port 1, summed over the interfaces,
# one "<name> <value>" line each:
#   hw_counters.sh <ibdev> [<ibdev> ...]
# nccom_test_result.py takes a before and an after snapshot of this and checks that a byte counter
# (rx_bytes, tx_bytes, rdma_read_bytes, ...) increased, which a run over TCP would not do: the
# counters live under the EFA device's own sysfs port, not the node's default network interface.
# A trn2.48xlarge pod has 16 interfaces and the collective spreads its traffic over them, so the
# counters of one interface alone can stay flat while the run moves data over the others.
set -uo pipefail
# A container does not see the port's hw_counters directory in sysfs, so read them over netlink
# with rdma(8) (iproute2), which the image has; fall back to sysfs where it is visible.
for dev in "$@"; do
  if out=$(rdma statistic show link "$dev/1" 2>/dev/null) && [ -n "$out" ]; then
    echo "$out" | awk 'NR > 1 && NF == 2 {print $1, $2}'
  else
    for f in /sys/class/infiniband/"$dev"/ports/1/hw_counters/*; do
      [ -f "$f" ] && echo "$(basename "$f") $(cat "$f" 2>/dev/null || echo 0)"
    done
  fi
done | awk '{s[$1]+=$2} END {for (k in s) print k, s[k]}' | sort
