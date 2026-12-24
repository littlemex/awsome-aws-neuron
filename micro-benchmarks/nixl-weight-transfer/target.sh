#!/usr/bin/env bash
# The target pod's entry point (the passive side of every transfer in both workloads): sets up the
# nixl/torch_neuronx venv, runs the chosen workload's --mode target process(es), and exits. This
# pod is not the evidence Job ../../examples/common/run_example.py collects from (the initiator is:
# it is the side that measures elapsed time and issues the RDMA READs) so it prints no [RESULT]
# line; its own before/after EFA counters are logged for a human to read beside the initiator's,
# but README.md's checks only use the initiator's (see "Known limits": the target side's own
# rdma_read/rdma_write counters stay at 0 for a READ, by design -- the initiator pulls, the target
# never "sends").
set -uo pipefail
cd /work
bash /opt/nixl-wt/setup_env.sh

PYVER=$(/opt/venv/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
SITE="/opt/venv/lib/python${PYVER}/site-packages"
export PATH="/opt/venv/bin:$PATH"
export LD_LIBRARY_PATH="/opt/amazon/efa/lib:${SITE}/nvidia/cuda_runtime/lib:/opt/aws/neuron/lib:/opt/cuda-stubs:${SITE}/.nixl_cu12.mesonpy.libs:${SITE}/.nixl_cu12.mesonpy.libs/plugins${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="${SITE}/nixl_cu12.libs/nixl"
export FI_EFA_ENABLE_SHM_TRANSFER=0
# Importing nixl_cu12 and torch_neuronx in the same process, in the wrong order, intermittently
# hung or left createXferReq unable to find a backend for some devices once 4 or more of
# fanout_bench.py's per-device worker processes did it at once; this and the import order inside
# fanout_bench.py/tensor_bench.py (torch_neuronx before nixl_cu12 in every process) are both
# needed (see README.md, "Known limits").
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

DEVICES=$(seq -s, 0 $((NIXL_WT_DEVICE_COUNT - 1)))
IBDEVS=$(bash /opt/nixl-wt/efa_iface.sh | tr '\n' ' ')
BEFORE=$([ -n "$IBDEVS" ] && bash /opt/nixl-wt/hw_counters.sh $IBDEVS || true)
echo "[TARGET] node=${NODE_NAME:-} devices=$DEVICES efa_interfaces=$IBDEVS workload=$NIXL_WT_WORKLOAD"

if [ "$NIXL_WT_WORKLOAD" = "tensors" ]; then
  python3 /opt/nixl-wt/tensor_bench.py --mode target --device 0 --port "$NIXL_WT_PORT_BASE" \
    --reps "$NIXL_WT_REPS" --mem "$NIXL_WT_MEM" --backend "$NIXL_WT_BACKEND" --out /work/target_raw.json
else
  python3 /opt/nixl-wt/fanout_bench.py --mode target --devices "$DEVICES" \
    --concurrency "$NIXL_WT_CONCURRENCY" --sizes-mib "$NIXL_WT_SIZES_MIB" --reps "$NIXL_WT_REPS" \
    --port-base "$NIXL_WT_PORT_BASE" --mem "$NIXL_WT_MEM" --backend "$NIXL_WT_BACKEND" --out /work/target_raw.json
fi
status=$?

AFTER=$([ -n "$IBDEVS" ] && bash /opt/nixl-wt/hw_counters.sh $IBDEVS || true)
echo "[TARGET] efa counters before: $BEFORE"
echo "[TARGET] efa counters after:  $AFTER"
echo "[TARGET] exit $status"
exit "$status"
