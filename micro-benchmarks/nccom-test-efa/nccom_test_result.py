"""Writes the result file of the nccom-test EFA run, for ../../examples/common/result_line.py.

Takes the exit status of nccom-test, its own --report-to-json-file output, and a before/after
snapshot of both pods' EFA hardware counters (one "<name> <value>" line per counter, summed over
every EFA interface of the pod, from hw_counters.sh), and checks:

  - nccom_test_passed: nccom-test (run with --check, which validates every result against a
    CPU-computed expected value) exited 0.
  - measured_bandwidth_positive: the JSON report has at least one size and its largest size's
    busbw(GB/s) is greater than 0. Small sizes round to 0.00 in nccom-test's own output, so only
    the largest size is required to be positive.
  - efa_bytes_moved_on_launcher / efa_bytes_moved_on_worker: a byte counter of the pod's EFA
    interface (rx_bytes, tx_bytes, rdma_read_bytes, ...) increased from before to after. This is
    the check that catches a silent fall-back to TCP: the collective can complete over the node's
    default network interface without moving this instance's EFA counters at all.
  - two_distinct_nodes: the launcher and the worker pod landed on different nodes, which is what
    the manifest's podAntiAffinity is for.

  python3 nccom_test_result.py --status N --raw-json FILE --launcher-before TEXT
    --launcher-after TEXT --worker-before TEXT --worker-after TEXT --launcher-node NAME
    --worker-node NAME --op NAME --world-size N --out FILE
"""

import argparse
import json


def parse_counters(text: str) -> dict:
    counters = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
            counters[parts[0]] = int(parts[1])
    return counters


def bytes_increased(before: str, after: str) -> bool:
    b, a = parse_counters(before), parse_counters(after)
    return any(name.endswith("bytes") and a.get(name, 0) > b.get(name, 0) for name in a)


def bytes_delta(before: str, after: str) -> dict:
    b, a = parse_counters(before), parse_counters(after)
    return {name: a[name] - b.get(name, 0) for name in sorted(a) if name.endswith("bytes")}


def max_busbw(raw_json_path: str) -> float:
    try:
        with open(raw_json_path) as f:
            rows = json.load(f).get("results", [])
    except (OSError, json.JSONDecodeError):
        return 0.0
    sizes = [r for r in rows if "size(B)" in r]
    if not sizes:
        return 0.0
    largest = max(sizes, key=lambda r: r["size(B)"])
    return float(largest.get("busbw(GB/s)", 0.0))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--status", type=int, required=True)
    p.add_argument("--raw-json", required=True)
    p.add_argument("--launcher-before", default="")
    p.add_argument("--launcher-after", default="")
    p.add_argument("--worker-before", default="")
    p.add_argument("--worker-after", default="")
    p.add_argument("--launcher-node", default="")
    p.add_argument("--worker-node", default="")
    p.add_argument("--op", required=True)
    p.add_argument("--world-size", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    busbw = max_busbw(a.raw_json)
    result = {
        "operation": a.op,
        "world_size": a.world_size,
        "nodes": 2,
        "launcher_node": a.launcher_node,
        "worker_node": a.worker_node,
        "max_bus_bandwidth_gbps": busbw,
        "efa_bytes_delta_launcher": bytes_delta(a.launcher_before, a.launcher_after),
        "efa_bytes_delta_worker": bytes_delta(a.worker_before, a.worker_after),
        "checks": {
            "nccom_test_passed": a.status == 0,
            "measured_bandwidth_positive": busbw > 0,
            "efa_bytes_moved_on_launcher": bytes_increased(a.launcher_before, a.launcher_after),
            "efa_bytes_moved_on_worker": bytes_increased(a.worker_before, a.worker_after),
            "two_distinct_nodes": bool(a.launcher_node) and bool(a.worker_node) and a.launcher_node != a.worker_node,
        },
    }
    with open(a.out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
