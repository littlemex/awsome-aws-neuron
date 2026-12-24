"""Does a strided device-to-device copy_ (writing into a column slice of a larger tensor) land
the right values on this trn2 chip, under the normal full torch-neuronx SDK runtime?

dst[:, col_start:col_start+col_width].copy_(src[src_offset_rows:src_offset_rows+rows, :]) is the
shape a fused-QKV projection's column-range write takes. This script reproduces that pattern with
12 strided shapes x 5 seeds = 60 trials, plus a 2-shape x 5-seed = 10-trial rows_only control (a
plain, non-strided full-row copy_), across five execution modes: the plain op, the plain op again
with TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1 (which restricts the framework's own
automatic CPU fallback to ops that have no Neuron implementation at all, narrower than whatever
fallback policy applies when the variable is unset -- it does not turn every implicit fallback into
a hard error), two workarounds (copy through a contiguous temporary; copy one row at a time), and a
src_only_strided variant that strides the read side instead of the write side. Every trial compares
the device result against the identical computation on CPU, element-by-element, in the stored bf16
dtype (no tolerance: copy_ does not round).

torch_neuronx reads TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS at import time, so the
fallback_only mode is NOT just a different code path inside one process: the variable is set (and
every other mode's is left unset) in a freshly spawned Python subprocess, before that subprocess
imports torch_neuronx at all. Running everything in one process would make the variable's effect
untestable (either every mode would share whatever value the Job happened to export, or setting it
mid-process after torch_neuronx is already imported would do nothing). The default Job runs every
mode as its own subprocess, each written as a small, self-contained result file this orchestrating
process reads back.

This is a from-scratch reimplementation, not a copy of anyone else's script: the shapes/seeds below
were chosen to exercise the same kind of access pattern a fused-QKV write would, independent of any
other runtime's result. No external code is copied into this file.

Usage: python3 devcopy_test.py --result-file /work/result.json [--modes normal,fallback_only,...]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

# The value this process was started with, read before torch_neuronx is imported: the 2026-12-24
# run showed the variable as "1" after the import in every mode, including the ones started without
# it, so the value after the import says nothing about what the parent passed.
ENV_AT_START = None

# ---------------------------------------------------------------------------
# Test shapes: (rows, total_cols, col_start, col_width, src_offset_rows, seed_start), run at 5 seeds
# each. Chosen to cover small/large row counts, column offsets at 0 / middle / end, and the
# 2048x3072 scale a real fused-QKV projection could use.
# ---------------------------------------------------------------------------
STRIDED_SHAPES = [
    (16, 8, 0, 4, 0, 1210),
    (16, 8, 4, 4, 0, 1070),
    (16, 8, 2, 4, 3, 1006),
    (32, 16, 5, 7, 11, 1380),
    (8, 24, 10, 6, 2, 1510),
    (64, 32, 17, 9, 5, 1078),
    (128, 64, 31, 17, 23, 1605),
    (4, 2048, 777, 333, 9, 1510),
    (896, 1024, 0, 128, 0, 1919),
    (896, 1024, 128, 128, 128, 1786),
    (896, 1024, 896, 128, 0, 1220),
    (2048, 3072, 2048, 512, 17, 1145),
]

# rows_only (control): col_start=0, col_width=total_cols -- a plain full-row copy_, not strided.
ROWS_ONLY_SHAPES = [
    (16, 8, 1885),
    (896, 1024, 1847),
]

ALL_MODES = ("normal", "fallback_only", "workaround_contig_tmp", "workaround_row_loop", "src_only_strided")
N_SEEDS = 5
FALLBACK_ENV = "TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS"


def build_strided_cases():
    cases = []
    for rows, total_cols, col_start, col_width, src_offset_rows, seed_start in STRIDED_SHAPES:
        for i in range(N_SEEDS):
            cases.append(dict(rows=rows, total_cols=total_cols, col_start=col_start, col_width=col_width,
                               src_offset_rows=src_offset_rows, seed=seed_start + i, rows_only=False))
    return cases


def build_rows_only_cases():
    cases = []
    for rows, total_cols, seed_start in ROWS_ONLY_SHAPES:
        for i in range(N_SEEDS):
            cases.append(dict(rows=rows, total_cols=total_cols, col_start=0, col_width=total_cols,
                               src_offset_rows=0, seed=seed_start + i, rows_only=True))
    return cases


def get_device():
    """The normal torch-neuronx (2.14.3) device is not torch_xla/PJRT: torch_neuronx registers a
    CUDA-style eager backend (device_count/current_device/synchronize) as a PrivateUse1 backend
    named "neuron". The Job requests exactly one aws.amazon.com/neuron device, which the device
    plugin always exposes as local index 0 inside the container regardless of its global id."""
    import torch
    import torch_neuronx
    if not torch_neuronx.device_count():
        raise RuntimeError("torch_neuronx.device_count() == 0; no neuron device visible")
    return torch.device("neuron:0"), torch_neuronx


def device_sanity_check(device, tn):
    import torch
    probe = torch.randn(4, 4, dtype=torch.bfloat16)
    probe_dev = probe.clone().to(device)
    tn.synchronize()
    # Asserted, not just recorded: a probe tensor that landed anywhere but the requested device
    # type fails the whole run immediately, rather than silently showing up as a passing check.
    assert probe_dev.device.type == device.type, f"probe landed on {probe_dev.device}, not {device}"
    return dict(
        device_str=str(device), device_count=tn.device_count(), current_device=tn.current_device(),
        probe_device_after_to=str(probe_dev.device), probe_device_type_asserted=True,
        probe_roundtrip_matches=bool(torch.equal(probe, probe_dev.cpu())),
        fallback_only_for_unimplemented_env=ENV_AT_START,
        fallback_only_for_unimplemented_env_after_import=os.environ.get(FALLBACK_ENV),
    )


def copy_mode_plain(dst_dev, src_dev, rows, col_start, col_width, src_offset_rows):
    dst_dev[:, col_start:col_start + col_width].copy_(src_dev[src_offset_rows:src_offset_rows + rows, :])


def copy_mode_workaround_contig_tmp(dst_dev, src_dev, rows, col_start, col_width, src_offset_rows):
    tmp = src_dev[src_offset_rows:src_offset_rows + rows, :].contiguous().clone()
    dst_dev[:, col_start:col_start + col_width].copy_(tmp)


def copy_mode_workaround_row_loop(dst_dev, src_dev, rows, col_start, col_width, src_offset_rows):
    for i in range(rows):
        dst_dev[i, col_start:col_start + col_width].copy_(src_dev[src_offset_rows + i, :])


def run_case(case, device, tn, mode):
    import torch
    dtype = torch.bfloat16
    rows, total_cols = case["rows"], case["total_cols"]
    col_start, col_width, src_offset_rows, seed = case["col_start"], case["col_width"], case["src_offset_rows"], case["seed"]
    torch.manual_seed(seed)

    if mode == "src_only_strided":
        # Strides the READ side instead of the write side: dst is a fresh contiguous (rows,
        # col_width) tensor; big_src is (rows, total_cols) and only a column slice of it is read.
        big_src_cpu = torch.randn(rows, total_cols, dtype=torch.float32).to(dtype)
        dst_dev = torch.zeros(rows, col_width, dtype=dtype).clone().to(device)
        big_src_dev = big_src_cpu.clone().to(device)
        assert dst_dev.device.type == device.type and big_src_dev.device.type == device.type, \
            f"a trial tensor landed off-device: dst={dst_dev.device} src={big_src_dev.device}"
        tn.clear_op_tracking()
        dst_dev.copy_(big_src_dev[:, col_start:col_start + col_width])
        tn.synchronize()
        fallback_ops = tn.get_fallback_ops()
        actual = dst_dev.cpu().float()
        expected = big_src_cpu[:, col_start:col_start + col_width].float()
        mismatch = (actual != expected)
        n_mismatch = int(mismatch.sum().item())
        return dict(mode=mode, rows=rows, total_cols=total_cols, col_start=col_start, col_width=col_width,
                    src_offset_rows=src_offset_rows, seed=seed, rows_only=False, n_mismatch=n_mismatch,
                    n_out_of_window_mismatch=0, n_total_elements=rows * col_width, fallback_ops=fallback_ops)

    dst_cpu = torch.randn(rows, total_cols, dtype=torch.float32).to(dtype)
    src_cpu = torch.randn(src_offset_rows + rows, col_width, dtype=torch.float32).to(dtype)
    dst_dev, src_dev = dst_cpu.clone().to(device), src_cpu.clone().to(device)
    assert dst_dev.device.type == device.type and src_dev.device.type == device.type, \
        f"a trial tensor landed off-device: dst={dst_dev.device} src={src_dev.device}"

    tn.clear_op_tracking()
    if mode in ("normal", "fallback_only"):
        copy_mode_plain(dst_dev, src_dev, rows, col_start, col_width, src_offset_rows)
    elif mode == "workaround_contig_tmp":
        copy_mode_workaround_contig_tmp(dst_dev, src_dev, rows, col_start, col_width, src_offset_rows)
    elif mode == "workaround_row_loop":
        copy_mode_workaround_row_loop(dst_dev, src_dev, rows, col_start, col_width, src_offset_rows)
    else:
        raise ValueError(f"unknown mode {mode}")
    tn.synchronize()
    fallback_ops = tn.get_fallback_ops()

    actual = dst_dev.cpu().float()
    expected = dst_cpu.clone().float()
    expected[:, col_start:col_start + col_width] = src_cpu[src_offset_rows:src_offset_rows + rows, :].float()
    mismatch = (actual != expected)
    window_mask = torch.zeros(rows, total_cols, dtype=torch.bool)
    window_mask[:, col_start:col_start + col_width] = True

    return dict(mode=mode, rows=rows, total_cols=total_cols, col_start=col_start, col_width=col_width,
                src_offset_rows=src_offset_rows, seed=seed, rows_only=case.get("rows_only", False),
                n_mismatch=int(mismatch.sum().item()),
                n_out_of_window_mismatch=int((mismatch & ~window_mask).sum().item()),
                n_total_elements=rows * total_cols, fallback_ops=fallback_ops)


def run_mode(mode, device, tn):
    cases = build_strided_cases() if mode == "src_only_strided" else build_strided_cases() + build_rows_only_cases()
    sanity = device_sanity_check(device, tn)
    t0 = time.time()
    results = [run_case(c, device, tn, mode) for c in cases]
    elapsed = time.time() - t0

    strided = [r for r in results if not r["rows_only"]]
    rows_only = [r for r in results if r["rows_only"]]
    any_fallback_ops = sorted(set(op for r in results for op in r.get("fallback_ops", [])))
    summary = dict(
        mode=mode, elapsed_sec=elapsed, n_trials=len(results),
        total_elements=sum(r["n_total_elements"] for r in results),
        total_mismatch=sum(r["n_mismatch"] for r in results),
        n_rows_only_trials=len(rows_only), rows_only_mismatch=sum(r["n_mismatch"] for r in rows_only),
        n_strided_trials=len(strided), strided_mismatch=sum(r["n_mismatch"] for r in strided),
        strided_out_of_window_mismatch=sum(r["n_out_of_window_mismatch"] for r in strided),
        n_bad_cases=sum(1 for r in results if r["n_mismatch"] > 0),
        all_elements_match=(sum(r["n_mismatch"] for r in results) == 0),
        # None (not True) when this mode ran no rows_only trial at all, so a subset run (for
        # example --modes src_only_strided) cannot make the aggregate rows_only check pass by
        # having nothing to check.
        rows_only_control_matches=(sum(r["n_mismatch"] for r in rows_only) == 0) if rows_only else None,
        any_fallback_ops=any_fallback_ops, ran_entirely_on_device=(len(any_fallback_ops) == 0),
    )
    # Every mismatching trial, strided or rows_only control, not just the strided ones.
    bad_cases = [r for r in results if r["n_mismatch"] > 0]
    return sanity, summary, bad_cases


def run_single_mode_subprocess(mode: str) -> dict:
    """Spawns a fresh `python3 devcopy_test.py --single-mode <mode>` so FALLBACK_ENV is only ever
    read by that child's own torch_neuronx import -- never by a process that might already have
    torch_neuronx imported under a different value, and never shared across modes."""
    env = dict(os.environ)
    if mode == "fallback_only":
        env[FALLBACK_ENV] = "1"
    else:
        env.pop(FALLBACK_ENV, None)
    with tempfile.NamedTemporaryFile(mode="r", suffix=".json", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run([sys.executable, os.path.abspath(__file__), "--single-mode", mode,
                         "--result-file", tmp_path], env=env, check=True)
        with open(tmp_path) as f:
            return json.load(f)
    finally:
        os.unlink(tmp_path)


def main():
    global ENV_AT_START
    ENV_AT_START = os.environ.get(FALLBACK_ENV)
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default=",".join(ALL_MODES))
    ap.add_argument("--result-file", default=os.environ.get("RL_RESULT_FILE", "/work/result.json"))
    ap.add_argument("--single-mode", default=None,
                     help="internal: run exactly this one mode in the current process and exit "
                          "(used by the subprocess this script spawns per mode)")
    a = ap.parse_args()

    if a.single_mode:
        device, tn = get_device()
        sanity, summary, bad_cases = run_mode(a.single_mode, device, tn)
        with open(a.result_file, "w") as f:
            json.dump({"sanity": sanity, "summary": summary, "n_bad_cases_detail": bad_cases}, f)
        return

    modes = [m for m in a.modes.split(",") if m]
    if not modes:
        sys.exit("[ERROR] --modes resolved to an empty list; nothing would run")

    result = {
        "purpose": "strided device-to-device copy_ (dst[:, col_start:col_start+col_width].copy_(src[...])) "
                   "on the normal full torch-neuronx SDK runtime -- does it ever land the wrong values?",
        "device_backend": "torch_neuronx PrivateUse1 eager backend (torch.device('neuron:0')); NOT torch_xla/PJRT",
        "modes": {},
    }
    for mode in modes:
        mode_result = run_single_mode_subprocess(mode)
        result["modes"][mode] = mode_result
        print(f"[MODE DONE] {mode}: {json.dumps(mode_result['summary'])}", flush=True)
        with open(a.result_file, "w") as f:
            json.dump(result, f, indent=2)

    summaries = {m: d["summary"] for m, d in result["modes"].items()}
    sanities = {m: d["sanity"] for m, d in result["modes"].items()}
    rows_only_checked = [s["rows_only_control_matches"] for s in summaries.values() if s["rows_only_control_matches"] is not None]
    result["checks"] = {
        "ran_on_neuron_device": all(s["probe_device_type_asserted"] and s["probe_roundtrip_matches"]
                                     for s in sanities.values()),
        "all_elements_match": all(s["all_elements_match"] for s in summaries.values()),
        "no_cpu_fallback_ops_any_mode": all(s["ran_entirely_on_device"] for s in summaries.values()),
        "fallback_only_env_recorded_correctly": (
            "fallback_only" not in sanities or sanities["fallback_only"]["fallback_only_for_unimplemented_env"] == "1"
        ) and all(s["fallback_only_for_unimplemented_env"] != "1" for m, s in sanities.items() if m != "fallback_only"),
    }
    # Only asserted when at least one requested mode actually ran a rows_only trial -- see
    # run_mode()'s own comment on why "no control ran" must not read as "the control passed".
    if rows_only_checked:
        result["checks"]["rows_only_control_matches"] = all(rows_only_checked)
    with open(a.result_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[DONE] devcopy_test modes={modes} checks={result['checks']}", flush=True)


if __name__ == "__main__":
    main()
