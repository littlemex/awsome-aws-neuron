"""Merges the FSDP2 precision result, the NKI FP8 matmul micro-check result, the torchao
scale-config probe result, and the one-shot UNSAFE_FP8FNCAST re-run of the matmul check into the
one result file `result_line.py` reads: a single JSON document whose "checks" is the union of
all four.

Each source script's own result holds step-by-step metrics and TorchDispatchMode capture records
(every `aten.*` op a probe dispatched, with its args' dtype/shape/device and, for a tensor-subclass
arg, the inner-dtype unwrap) that are real evidence but, pasted in full, would make the merged
result thousands of lines long -- AGENTS.md's "Accountability" asks for a result file "a few dozen
lines". So this script keeps only the few fields the README's conclusions actually cite (did it run,
what raised, the final step, which ops were dispatched, one sample of the inner dtype they carried)
in the result file it writes, and prints everything else to stdout as one "[FP8-DETAIL] <json>"
line instead -- `run_example.py` (unmodified; this is examples/common's existing, documented
behavior) writes every line the pod printed into the one full log beside the result, so that line is
where the step-by-step/dispatch-level records live, not pasted into any PR. This script also probes
the `torchao`/`torchao-neuron`/`torchtitan-neuron` versions itself (under "example_packages" in the
result), rather than adding them to examples/common's shared `PACKAGES` list: those three names are
specific to this one example, not something every example should carry.

  python3 merge_results.py fsdp2-result.json matmul-result.json scale-probe-result.json \\
      matmul-unsafe-fncast-result.json result.json
"""

import json
import sys
from importlib import metadata

EXAMPLE_PACKAGES = ("torchao", "torchao-neuron", "torchtitan-neuron")


def _version(name: str):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _last(seq: list, default=None):
    return seq[-1] if seq else default


def _summarize_op_calls(calls: list) -> dict:
    """Reduces a TorchDispatchMode capture (a list of `{"op", "args": [...]}`, each arg possibly
    carrying an "inner" unwrap of a tensor-subclass's wrapped dtype) to the two facts the README's
    conclusions cite: which ops were actually dispatched, and one sample of the inner dtype a
    dispatched tensor-subclass arg carried. The full per-call list (often a dozen near-duplicate
    entries, one per training step) is not reproduced here; it stays in "detail"."""
    ops = sorted({c.get("op") for c in calls if c.get("op")})
    inner_dtype = None
    for c in calls:
        for arg in c.get("args", []):
            inner = arg.get("inner")
            if inner and inner.get("_data_dtype"):
                inner_dtype = inner["_data_dtype"]
                break
        if inner_dtype:
            break
    return {"ops_dispatched": ops, "sample_inner_dtype": inner_dtype}


def _case_outcome(case: dict) -> dict:
    """One compact line per scale_config_probe.py probe case (`fsdp2_vs_no_fsdp2`'s 5 configs,
    `cpu_fallback_check`'s 2 variants, `float8_linear_op_level_evidence`): whether it ran, and if it
    did, whether a real `_scaled_mm` was dispatched and the one inner dtype a tensor-subclass
    argument carried -- the two facts behind every "ran, but ..." matrix cell in README. The
    exception message (if it raised) is not repeated here: it is already quoted in README/PR prose,
    verbatim, and the full case (every captured op call) is in "detail"."""
    if not case.get("ran"):
        return {"ran": False, "error_type": case.get("error_type")}
    out = {"ran": True}
    if "scaled_mm_dispatched" in case:
        out["scaled_mm_dispatched"] = case["scaled_mm_dispatched"]
    inner_dtype = _summarize_op_calls(case.get("fp8_op_calls", [])).get("sample_inner_dtype")
    if inner_dtype:
        out["sample_inner_dtype"] = inner_dtype
    return out


def summarize_fsdp2(fsdp2: dict) -> tuple:
    # Keep only "ran and the final loss" (plus weights_moved/precision_config, needed for the one
    # claim the PR makes about this data: bf16 and fp32-master are genuinely distinct runs, not a
    # reused result under two names) or "ran and the error type" per mode; grad_norm, step count,
    # the per-dispatch fp8_op_dispatched flag (already a "checks" entry) and the full error message
    # (quoted verbatim in README/PR prose already) all move to "detail" instead.
    modes, detail_modes = {}, {}
    for name, m in fsdp2.get("modes", {}).items():
        detail_modes[name] = m
        if m.get("ran"):
            last = _last(m.get("steps", []), {})
            modes[name] = {"ran": True, "final_loss": last.get("loss"), "weights_moved": m.get("weights_moved"),
                           "precision_config": m.get("precision_config")}
        else:
            modes[name] = {"ran": False, "error_type": m.get("error_type")}
    summary = {"device": fsdp2.get("device"), "backend": fsdp2.get("backend"), "world_size": fsdp2.get("world_size"),
               "modes": modes, "checks": fsdp2.get("checks", {})}
    return summary, {"modes": detail_modes, "observations": fsdp2.get("observations", {})}


def _compact_instruction_evidence(evidence: dict) -> dict:
    """Flattens `instruction_level_evidence`'s `src1_src2_dtype_counts` (a list of one dict per
    distinct dtype pair the compiled MATMUL instructions used) into one short string per pair, e.g.
    "fp8e4/fp8e4 x2" -- the same fact (which ISA dtype the chip's own instruction encoding used, and
    how many instructions), without a nested list of nested dicts."""
    if not evidence or not evidence.get("profiled"):
        return evidence
    counts = evidence.get("src1_src2_dtype_counts") or []
    out = dict(evidence)
    out["src1_src2_dtype"] = [f"{c['src1_dtype']}/{c['src2_dtype']} x{c['count']}" for c in counts]
    out.pop("src1_src2_dtype_counts", None)
    if out.get("reason") is None:
        out.pop("reason", None)
    return out


def summarize_matmul(matmul: dict) -> tuple:
    dtypes, detail = {}, {}
    for name, v in matmul.get("dtypes", {}).items():
        detail[name] = v
        if v.get("ran"):
            dtypes[name] = {"ran": True,
                            "instruction_level_evidence": _compact_instruction_evidence(v.get("instruction_level_evidence"))}
        else:
            dtypes[name] = {"ran": False, "error_type": v.get("error_type")}
    return {"dtypes": dtypes}, {"dtypes": detail}


def summarize_probe(probe: dict) -> tuple:
    # Everything that names *why* (the source-file citations, the full per-call capture, every
    # probed case's exception message) moves to "detail"; README/PR already quote the exception
    # text and the source citations as commit-pinned permalinks, so the summary only needs to say
    # which named configuration ran or raised, and (via _case_outcome) the one or two facts that
    # decide each matrix cell. `cpu_fallback_check` and `probe_scaled_mm_backward` are secondary
    # negative controls (do they change the outcome / is this a general PyTorch limitation) that
    # the README cites by name but not by value, so they move to "detail" entirely.
    detail = {k: probe.get(k) for k in ("fsdp2_vs_no_fsdp2", "cpu_fallback_check", "float8_linear_op_level_evidence",
                                         "probe_scaled_mm", "probe_scaled_mm_backward", "probe_float8_linear_training",
                                         "scaled_mm_rejection_source", "fallback_mechanism_source",
                                         "torchao_dtype_translation")}
    summary = {
        "any_fp8_labeled_config_forward_completed": probe.get("any_fp8_labeled_config_forward_completed"),
        "fsdp2_vs_no_fsdp2": {k: _case_outcome(v) for k, v in probe.get("fsdp2_vs_no_fsdp2", {}).items()},
        "float8_linear_op_level_evidence": _case_outcome(probe.get("float8_linear_op_level_evidence", {})),
        "probe_scaled_mm": {f"{it['dtype']}_{it['granularity']}": it.get("ran")
                            for it in probe.get("probe_scaled_mm", [])},
        "probe_float8_linear_training": {it["recipe"]: it.get("ran")
                                         for it in probe.get("probe_float8_linear_training", [])},
        "instruction_level_evidence": _compact_instruction_evidence(probe.get("instruction_level_evidence")),
    }
    return summary, detail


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

    fsdp2_summary, fsdp2_detail = summarize_fsdp2(fsdp2)
    matmul_summary, matmul_detail = summarize_matmul(matmul)
    # The UNSAFE_FP8FNCAST re-run repeats all three dtypes (nki_fp8_matmul_check.py has no --dtype
    # selector), but only float8_e4m3fn is the point of re-running it; the full re-run (all three
    # dtypes, unchanged for float8_e4m3/float8_e5m2) goes to "detail", and the one fact this re-run
    # exists to answer stays in the summary as "unsafe_fp8fncast_e4m3fn_now_runs" below.
    _, unsafe_detail = summarize_matmul(unsafe_fncast)
    probe_summary, probe_detail = summarize_probe(probe)

    # "unsafe_fp8fncast_e4m3fn_now_runs" is real evidence (the README's UNSAFE_FP8FNCAST section
    # cites it) but not a run-health assertion -- on real hardware it is `False`, which is the
    # expected, recorded outcome, not a failed run, so it stays out of "checks".
    merged = {
        **fsdp2_summary,
        "nki_fp8_matmul_check": matmul_summary,
        "scale_config_probe": probe_summary,
        "unsafe_fp8fncast_e4m3fn_now_runs": unsafe_fncast.get("dtypes", {}).get("float8_e4m3fn", {}).get("ran"),
        "example_packages": {n: v for n in EXAMPLE_PACKAGES if (v := _version(n))},
        "checks": {**fsdp2.get("checks", {}),
                   **{f"matmul_{k}": v for k, v in matmul.get("checks", {}).items()},
                   **{f"scaleprobe_{k}": v for k, v in probe.get("checks", {}).items()}},
    }
    with open(out_file, "w") as f:
        json.dump(merged, f)

    # The step-by-step/dispatch-level records "merged" above omits: printed to stdout, not written
    # to out_file, so run_example.py's existing (unmodified) full-log capture is where they land.
    detail = {"fsdp2_precision": fsdp2_detail, "nki_fp8_matmul_check": matmul_detail,
              "nki_fp8_matmul_check_unsafe_fp8fncast": unsafe_detail, "scale_config_probe": probe_detail}
    print("[FP8-DETAIL] " + json.dumps(detail, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
