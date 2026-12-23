#!/usr/bin/env bash
# Prints every RDMA statistic of one EFA interface's port 1, one "<name> <value>" line each:
#   hw_counters.sh <ibdev>
# grpo_two_node_result.py takes a before and an after snapshot of this and checks that a byte
# counter (rx_bytes, tx_bytes, rdma_read_bytes, ...) increased, which a run over TCP would not do.
#
# This started as a copy of micro-benchmarks/nccom-test-efa's script of the same name, which reads
# /sys/class/infiniband/<ibdev>/ports/1/hw_counters/*. On this cluster that directory does not
# exist for any of a node's 16 EFA interfaces, checked directly (kubectl exec, both idle and while
# this example's own NIXL traffic was live) -- not an artifact of this example. "rdma statistic
# show link <ibdev>/1" (the rdma tool of iproute2, already in this image, confirmed with `which
# rdma`) reads the same per-port RDMA byte and packet counters through netlink instead of sysfs and
# does return them; its "<name> <value>" lines parse the same way this script's sysfs version did,
# so grpo_two_node_result.py needed no change.
set -uo pipefail
dev=$1
rdma statistic show link "$dev/1" 2>/dev/null
