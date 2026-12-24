"""Writes the result file of the initiator pod, for ../../examples/common/result_line.py.

Takes the exit status and the raw JSON fanout_bench.py or tensor_bench.py wrote, plus a
before/after snapshot of the initiator pod's own EFA hardware counters (one "<name> <value>" line
per counter, summed over every EFA interface of the pod, from hw_counters.sh -- the same counter
parsing as micro-benchmarks/nccom-test-efa/nccom_test_result.py, adapted here because this
example's raw JSON and checks are its own), and checks:

  - workload_ran: the python benchmark script exited 0.
  - efa_bytes_moved: a byte counter of the initiator's EFA interface(s) increased from before to
    after. The target side's own counters are not used for this: a nixl READ is driven by the
    initiator, and the earlier real-hardware matrix this example's README.md builds on
    (an earlier single-device, single-tensor check) found the target's rdma_read/rdma_write counters stay
    at 0 throughout, by design, not as a sign the transfer missed EFA.
  - fanout workload only: aggregate_bandwidth_positive (every concurrency level's and every
    size's measured aggregate GB/s is greater than 0) and data_verified (the one device per phase
    that read back its buffer matched the non-zero pattern the target wrote, see
    fanout_bench.py's VERIFY_PATTERN).
  - tensors workload only: batched_bandwidth_positive, per_tensor_bandwidth_positive,
    batched_verified, per_tensor_verified.

  python3 result_builder.py --workload fanout|tensors --raw-json FILE --status N
    --efa-before TEXT --efa-after TEXT --node NAME --out FILE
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workload", choices=["fanout", "tensors"], required=True)
    p.add_argument("--raw-json", required=True)
    p.add_argument("--status", type=int, required=True)
    p.add_argument("--efa-before", default="")
    p.add_argument("--efa-after", default="")
    p.add_argument("--node", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    try:
        with open(a.raw_json) as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError):
        raw = None

    checks = {"workload_ran": a.status == 0, "efa_bytes_moved": bytes_increased(a.efa_before, a.efa_after)}
    extra = {}
    if raw is None:
        checks["workload_ran"] = False
    elif a.workload == "fanout":
        extra["phases"] = raw
        checks["aggregate_bandwidth_positive"] = bool(raw) and all(
            g > 0 for ph in raw for g in ph.get("aggregate_GBps", []))
        checks["data_verified"] = bool(raw) and all(
            v is True for ph in raw for v in ph.get("verified", {}).values() if v is not None)
    else:
        extra.update(raw)
        checks["batched_bandwidth_positive"] = bool(raw.get("batched_GBps")) and all(g > 0 for g in raw["batched_GBps"])
        checks["per_tensor_bandwidth_positive"] = bool(raw.get("per_tensor_GBps")) and all(
            g > 0 for g in raw["per_tensor_GBps"])
        checks["batched_verified"] = raw.get("batched_verified") is True
        checks["per_tensor_verified"] = raw.get("per_tensor_verified") is True

    result = {
        "workload": a.workload,
        "node": a.node,
        "efa_bytes_delta": bytes_delta(a.efa_before, a.efa_after),
        **extra,
        "checks": checks,
    }
    with open(a.out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
