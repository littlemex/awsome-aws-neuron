#!/usr/bin/env bash
# Prints every RDMA statistic of one or more EFA interfaces' port 1, one "<name> <value>" line
# each, one interface's lines after another:
#   hw_counters.sh <ibdev> [<ibdev> ...]
# grpo_two_node_result.py takes a before and an after snapshot of this and checks that a byte
# counter (rx_bytes, tx_bytes, rdma_read_bytes, ...) increased, which a run over TCP would not do;
# it sums every line with the same counter name, so giving more than one ibdev (TP>=4, one EFA per
# Neuron device instead of the single EFA a TP<=2 pod has) reports the pod's total across all of
# them, not just the first.
#
# This started as a copy of micro-benchmarks/nccom-test-efa's script of the same name, which reads
# /sys/class/infiniband/<ibdev>/ports/1/hw_counters/*. On this cluster that directory does not
# exist for any of a node's 16 EFA interfaces, checked directly (kubectl exec, both idle and while
# this example's own NIXL traffic was live) -- not an artifact of this example. "rdma statistic
# show link <ibdev>/1" (the rdma tool of iproute2, already in this image, confirmed with `which
# rdma`) reads the same per-port RDMA byte and packet counters through netlink instead of sysfs and
# does return them; its "<name> <value>" lines parse the same way this script's sysfs version did,
# so grpo_two_node_result.py needed no change beyond summing repeated names.
set -uo pipefail
for dev in "$@"; do
  rdma statistic show link "$dev/1" 2>/dev/null
done
