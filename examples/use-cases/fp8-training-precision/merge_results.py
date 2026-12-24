"""Merges the FSDP2 precision result, the NKI FP8 matmul micro-check result, the torchao
scale-config probe result, and the one-shot UNSAFE_FP8FNCAST re-run of the matmul check into the
one result file `result_line.py` reads: a single JSON document whose "checks" is the union of
all four.

  python3 merge_results.py fsdp2-result.json matmul-result.json scale-probe-result.json \\
      matmul-unsafe-fncast-result.json result.json
"""

import json
import sys


def main() -> None:
    fsdp2_file, matmul_file, probe_file, unsafe_fncast_file, out_file = sys.argv[1:6]
    with open(fsdp2_file) as f:
        fsdp2 = json.load(f)
    with open(matmul_file) as f:
        matmul = json.load(f)
    with open(probe_file) as f:
        probe = json.load(f)
    with open(unsafe_fncast_file) as f:
        unsafe_fncast = json.load(f)
    # "unsafe_fp8fncast_e4m3fn_now_runs" is real evidence (the README's UNSAFE_FP8FNCAST section
    # cites it) but not a run-health assertion -- on real hardware it is `False`, which is the
    # expected, recorded outcome, not a failed run, so it stays out of "checks".
    merged = {**fsdp2, "nki_fp8_matmul_check": matmul, "scale_config_probe": probe,
              "nki_fp8_matmul_check_unsafe_fp8fncast": unsafe_fncast,
              "unsafe_fp8fncast_e4m3fn_now_runs": unsafe_fncast.get(
                  "dtypes", {}).get("float8_e4m3fn", {}).get("ran"),
              "checks": {**fsdp2.get("checks", {}),
                         **{f"matmul_{k}": v for k, v in matmul.get("checks", {}).items()},
                         **{f"scaleprobe_{k}": v for k, v in probe.get("checks", {}).items()}}}
    with open(out_file, "w") as f:
        json.dump(merged, f)


if __name__ == "__main__":
    main()
