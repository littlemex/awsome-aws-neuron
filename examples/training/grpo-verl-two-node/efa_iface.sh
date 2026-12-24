#!/usr/bin/env bash
# Prints the ibdev name of the EFA interface(s) the EFA device plugin gave this pod, one per line.
# /sys/class/infiniband lists every interface of the node, not of the pod (16 on a trn2.48xlarge);
# the ones the pod may open are its /dev/infiniband/uverbs* devices. See the same technique in
# examples/training/verl/colocated/grpo.sh, which this is a copy of (naming an interface from a pod's
# own device files, not from the node's full list).
set -uo pipefail
for dev in /dev/infiniband/uverbs*; do
  [ -e "$dev" ] && cat "/sys/class/infiniband_verbs/$(basename "$dev")/ibdev"
done
