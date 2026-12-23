"""Merges the FSDP2 precision result and the NKI FP8 matmul micro-check result into the one
result file `result_line.py` reads: a single JSON document whose "checks" is the union of both.

  python3 merge_results.py fsdp2-result.json matmul-result.json result.json
"""

import json
import sys


def main() -> None:
    fsdp2_file, matmul_file, out_file = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(fsdp2_file) as f:
        fsdp2 = json.load(f)
    with open(matmul_file) as f:
        matmul = json.load(f)
    merged = {**fsdp2, "nki_fp8_matmul_check": matmul,
              "checks": {**fsdp2.get("checks", {}),
                         **{f"matmul_{k}": v for k, v in matmul.get("checks", {}).items()}}}
    with open(out_file, "w") as f:
        json.dump(merged, f)


if __name__ == "__main__":
    main()
