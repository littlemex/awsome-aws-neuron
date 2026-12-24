"""Combines mamba2_ssd_bwd.py's and gdn_bwd.py's own result files into the one result.json that
run_example.py's result_line.py reads, and computes the `checks` both scripts leave unset.

Usage: python3 merge_results.py <mamba2-result.json> <gdn-result.json> <output.json>
"""
import json
import math
import sys

# Every step's device loss must satisfy |d - c| <= REL_THRESHOLD * max(d, c) + ABS_THRESHOLD against
# the CPU loss of the same step: one continuous bound, with no switch between regimes.
#   REL_THRESHOLD (5%): bf16 has a unit roundoff of about 2**-8 ~= 0.39% per op, and one training
#   step chains many ops, so 5% leaves more than 10x margin for that compounding while still
#   catching a run that diverges while the loss is large.
#   ABS_THRESHOLD (0.002): about 0.06% of the initial loss (~3.5). It keeps the bound from becoming
#   a near-zero relative test between two near-zero numbers. The consequence, stated in the README:
#   once both losses are below about 0.002, this check no longer asserts that they agree.
REL_THRESHOLD = 0.05
ABS_THRESHOLD = 0.002

# "Converged" means the final loss fell under 10% of the very first step's loss, for BOTH the
# device and the CPU run of every config -- not merely "last step's loss < first step's loss",
# which a single noisy late step could satisfy without the run having actually converged.
LOSS_IMPROVEMENT_RATIO = 0.10


def all_configs_ran(seq_len_results: dict) -> bool:
    return bool(seq_len_results) and all(v.get("device_ok") and v.get("cpu_ok") for v in seq_len_results.values())


def no_cpu_fallback_ops(seq_len_results: dict) -> bool:
    """True only if every config's device run both (a) actually measured fallback ops via
    torch_neuronx.clear_op_tracking()/get_fallback_ops() in run_one() -- not merely recorded which
    device types a parameter tensor sits on, which a CPU-fallback op can satisfy by copying its
    result back without ever moving the parameter tensor itself -- and (b) measured zero of them."""
    if not seq_len_results:
        return False
    for v in seq_len_results.values():
        if not v.get("device_ok"):
            return False
        if v["device"].get("ran_entirely_on_device") is not True:
            return False
    return True


def _finite(xs) -> bool:
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def loss_improved_all_configs(seq_len_results: dict) -> bool:
    if not seq_len_results:
        return False
    for v in seq_len_results.values():
        dl, cl = v.get("device", {}).get("losses"), v.get("cpu", {}).get("losses")
        if not dl or not cl or not _finite(dl) or not _finite(cl):
            return False
        if not (dl[-1] < LOSS_IMPROVEMENT_RATIO * dl[0] and cl[-1] < LOSS_IMPROVEMENT_RATIO * cl[0]):
            return False
    return True


def device_cpu_loss_diff_below_threshold(seq_len_results: dict) -> bool:
    """Compares EVERY step's device loss against the identical step's CPU loss with the one
    continuous bound described at REL_THRESHOLD / ABS_THRESHOLD. NaN or inf fails."""
    if not seq_len_results:
        return False
    for v in seq_len_results.values():
        dl, cl = v.get("device", {}).get("losses"), v.get("cpu", {}).get("losses")
        if not dl or not cl or len(dl) != len(cl) or not _finite(dl) or not _finite(cl):
            return False
        for d, c in zip(dl, cl):
            if not (abs(d - c) <= REL_THRESHOLD * max(d, c) + ABS_THRESHOLD):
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
        "loss_diff_thresholds": {
            "relative_threshold": REL_THRESHOLD,
            "absolute_threshold": ABS_THRESHOLD,
        },
        "loss_improvement_ratio": LOSS_IMPROVEMENT_RATIO,
        "mamba2_ssd_bwd": mamba2,
        "gated_delta_net_bwd": gdn,
        "checks": {
            "mamba2_all_configs_ran": all_configs_ran(mamba2_sr),
            "mamba2_no_cpu_fallback_ops": no_cpu_fallback_ops(mamba2_sr),
            "mamba2_loss_improved_all_configs": loss_improved_all_configs(mamba2_sr),
            "mamba2_device_cpu_loss_diff_below_threshold": device_cpu_loss_diff_below_threshold(mamba2_sr),
            "gdn_all_configs_ran": all_configs_ran(gdn_sr),
            "gdn_no_cpu_fallback_ops": no_cpu_fallback_ops(gdn_sr),
            "gdn_loss_improved_all_configs": loss_improved_all_configs(gdn_sr),
            "gdn_device_cpu_loss_diff_below_threshold": device_cpu_loss_diff_below_threshold(gdn_sr),
            "gdn_solve_triangular_verified_on_neuron":
                gdn.get("ut_solve_probe", {}).get("neuron", {}).get("mode") == "triangular_solve",
        },
    }
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[MERGE DONE] checks={result['checks']}", flush=True)


if __name__ == "__main__":
    main()
