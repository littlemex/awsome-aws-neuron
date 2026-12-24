"""Combines mamba2_ssd_bwd.py's and gdn_bwd.py's own result files into the one result.json that
run_example.py's result_line.py reads, and computes the `checks` both scripts leave unset.

Usage: python3 merge_results.py <mamba2-result.json> <gdn-result.json> <output.json>
"""
import json
import sys

LOSS_DIFF_THRESHOLD = 0.01  # the largest observed device-vs-CPU loss diff in either script was
                             # 0.00467 (see each example's own README); this is more than double
                             # that, so it is a real bound, not a trivially loose one.


def all_configs_ran(seq_len_results: dict) -> bool:
    return bool(seq_len_results) and all(v.get("device_ok") and v.get("cpu_ok") for v in seq_len_results.values())


def params_stayed_on_neuron(seq_len_results: dict) -> bool:
    for v in seq_len_results.values():
        if not v.get("device_ok"):
            return False
        if v["device"]["param_device_types_seen"] != ["neuron"]:
            return False
    return True


def loss_decreased_all_configs(seq_len_results: dict) -> bool:
    return all(v.get("device_loss_decreased") and v.get("cpu_loss_decreased") for v in seq_len_results.values())


def device_cpu_loss_diff_below_threshold(seq_len_results: dict) -> bool:
    for v in seq_len_results.values():
        diffs = list(v.get("first_steps_abs_diff", []))
        if "device_last_mean10" in v and "cpu_last_mean10" in v:
            diffs.append(abs(v["device_last_mean10"] - v["cpu_last_mean10"]))
        if not diffs or max(diffs) >= LOSS_DIFF_THRESHOLD:
            return False
    return True


def main() -> None:
    mamba2_file, gdn_file, out_file = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(mamba2_file) as f:
        mamba2 = json.load(f)
    with open(gdn_file) as f:
        gdn = json.load(f)

    mamba2_sr = mamba2.get("seq_len_results", {})
    gdn_sr = gdn.get("seq_len_results", {})

    result = {
        "purpose": "Does the backward of a hybrid-model recurrent layer's pure-PyTorch scan "
                   "(no NKI/Triton custom op) compile and converge on trn2, for both halves of "
                   "the gap: Mamba2 SSD (chunked scan) and Gated DeltaNet (chunk + recurrent)?",
        "loss_diff_threshold": LOSS_DIFF_THRESHOLD,
        "mamba2_ssd_bwd": mamba2,
        "gated_delta_net_bwd": gdn,
        "checks": {
            "mamba2_all_configs_ran": all_configs_ran(mamba2_sr),
            "mamba2_params_stayed_on_neuron": params_stayed_on_neuron(mamba2_sr),
            "mamba2_loss_decreased_all_configs": loss_decreased_all_configs(mamba2_sr),
            "mamba2_device_cpu_loss_diff_below_threshold": device_cpu_loss_diff_below_threshold(mamba2_sr),
            "gdn_all_configs_ran": all_configs_ran(gdn_sr),
            "gdn_params_stayed_on_neuron": params_stayed_on_neuron(gdn_sr),
            "gdn_loss_decreased_all_configs": loss_decreased_all_configs(gdn_sr),
            "gdn_device_cpu_loss_diff_below_threshold": device_cpu_loss_diff_below_threshold(gdn_sr),
        },
    }
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[MERGE DONE] checks={result['checks']}", flush=True)


if __name__ == "__main__":
    main()
