#!/usr/bin/env bash
# The initiator pod's entry point (the active side): waits for the target pod's headless Service
# to have a resolvable DNS record, sets up the same venv as target.sh, runs the chosen workload's
# --mode initiator process (which issues the RDMA READs and times them), builds the result file
# with result_builder.py, and prints it for ../../examples/common/run_example.py with result_line.py.
set -uo pipefail
cd /work
bash /opt/nixl-wt/setup_env.sh

PYVER=$(/opt/venv/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
SITE="/opt/venv/lib/python${PYVER}/site-packages"
export PATH="/opt/venv/bin:$PATH"
export LD_LIBRARY_PATH="/opt/amazon/efa/lib:${SITE}/nvidia/cuda_runtime/lib:/opt/aws/neuron/lib:/opt/cuda-stubs:${SITE}/.nixl_cu12.mesonpy.libs:${SITE}/.nixl_cu12.mesonpy.libs/plugins${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NIXL_PLUGIN_DIR="${SITE}/nixl_cu12.libs/nixl"
export FI_EFA_ENABLE_SHM_TRANSFER=0
export TORCH_DEVICE_BACKEND_AUTOLOAD=0  # see target.sh for why

echo "[INITIATOR] waiting for $NIXL_WT_TARGET_HOST to resolve"
deadline=$((SECONDS + 120))
TARGET_IP=""
until TARGET_IP=$(getent hosts "$NIXL_WT_TARGET_HOST" 2>/dev/null | awk 'NR==1{print $1}') && [ -n "$TARGET_IP" ]; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "[INITIATOR] $NIXL_WT_TARGET_HOST did not resolve within 120s; continuing so the python script's own error is recorded"
    TARGET_IP="$NIXL_WT_TARGET_HOST"
    break
  fi
  sleep 3
done
# nixl's fetch_remote_metadata() calls inet_pton() on this value, which rejects a DNS name,
# so the resolved dotted-decimal IP (not the Service hostname) must be what we pass down.
echo "[INITIATOR] resolved $NIXL_WT_TARGET_HOST -> $TARGET_IP"

DEVICES=$(seq -s, 0 $((NIXL_WT_DEVICE_COUNT - 1)))
IBDEVS=$(bash /opt/nixl-wt/efa_iface.sh | tr '\n' ' ')
BEFORE=$([ -n "$IBDEVS" ] && bash /opt/nixl-wt/hw_counters.sh $IBDEVS || true)
echo "[INITIATOR] node=${NODE_NAME:-} devices=$DEVICES efa_interfaces=$IBDEVS workload=$NIXL_WT_WORKLOAD target=$NIXL_WT_TARGET_HOST ($TARGET_IP)"

if [ "$NIXL_WT_WORKLOAD" = "tensors" ]; then
  python3 /opt/nixl-wt/tensor_bench.py --mode initiator --device 0 --target-host "$TARGET_IP" \
    --port "$NIXL_WT_PORT_BASE" --reps "$NIXL_WT_REPS" --mem "$NIXL_WT_MEM" --backend "$NIXL_WT_BACKEND" \
    --out /work/initiator_raw.json
else
  python3 /opt/nixl-wt/fanout_bench.py --mode initiator --devices "$DEVICES" --target-host "$TARGET_IP" \
    --concurrency "$NIXL_WT_CONCURRENCY" --sizes-mib "$NIXL_WT_SIZES_MIB" --reps "$NIXL_WT_REPS" \
    --port-base "$NIXL_WT_PORT_BASE" --mem "$NIXL_WT_MEM" --backend "$NIXL_WT_BACKEND" --out /work/initiator_raw.json
fi
status=$?

AFTER=$([ -n "$IBDEVS" ] && bash /opt/nixl-wt/hw_counters.sh $IBDEVS || true)
echo "[INITIATOR] efa counters before: $BEFORE"
echo "[INITIATOR] efa counters after:  $AFTER"

python3 /opt/nixl-wt/result_builder.py --workload "$NIXL_WT_WORKLOAD" --raw-json /work/initiator_raw.json \
  --status "$status" --efa-before "$BEFORE" --efa-after "$AFTER" --node "${NODE_NAME:-}" --out /work/result.json
python3 /opt/nixl-wt/result_line.py /work/result.json /opt/nixl-wt
echo "[INITIATOR] exit $status"
exit "$status"
