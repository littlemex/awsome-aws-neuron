"""Does the trn2 chip itself execute an FP8 matmul? A forward-only NKI check, independent of
any training framework.

Every "FP8 training" path in this example's other script (torchao `Float8Linear`/`MXFP8Linear`)
is gated in Python by a platform-target string check (`torch_neuronx.utils.get_platform_target
().startswith("trn3")`) before it ever reaches the compiler -- so a `ValueError` from one of
those paths says a library chose not to try, not that the hardware refused. This script skips
that gate and asks the compiler and the Tensor Engine directly: compile and run one
`nisa.nc_matmul` whose operands are `float8_e4m3`/`float8_e4m3fn`/`float8_e5m2` NKI tiles.

Written per AWS's own `neuron-agentic-development` skills (`aws-neuron/neuron-agentic-development`
@dfdd033, SDK 2.34): `neuron-nki-docs`'s `api-nki-isa-tensor.md` documents `nc_matmul`'s basic
(non-`double_row`) input dtypes as `float8_e4m3/float8_e5m2/bfloat16/float16/tfloat32/float32`,
noting `float8_e4m3fn` (the OCP variant) is added only "Starting NeuronCore-v4" (trn3). The
`trn3`-only dtype is specifically the OCP `float8_e4m3fn` (range +/-448) -- `nl.float8_e4m3` is a
*different*, Trainium-native E4M3 encoding (range +/-240) that the same doc page lists as a basic
`nc_matmul` input on this trn2 (NeuronCore-v3) chip without restriction. This is not just a doc
claim: AWS's own production MoE inference kernel uses `nl.float8_e4m3` directly in an
`nisa.nc_matmul(..., perf_mode=double_row)` call on trn2.48xlarge
([`moe_ep_nki.py#L90`](https://github.com/uw-syfi/merlin/blob/b398747/merlin/serving/ergo/neuron/ops/moe_ep_nki.py#L90),
[`#L405-L407`](https://github.com/uw-syfi/merlin/blob/b398747/merlin/serving/ergo/neuron/ops/moe_ep_nki.py#L405-L407)),
and a neighboring file's comment on the two formats' shared bit pattern within Trainium's
narrower range --
[`attn_decode.py#L176`](https://github.com/uw-syfi/merlin/blob/b398747/merlin/serving/ergo/neuron/ops/attn_decode.py#L176):
`"Trainium E4M3 bytes (|x| <= 240: same bits)"` -- confirms the two encodings agree bit-for-bit
inside +/-240 but are not the same dtype. So testing all three dtypes here and expecting
`float8_e4m3`/`float8_e5m2` to run while `float8_e4m3fn` fails on trn2 is the conclusion this
example's own doc reading and a real production trn2 inference kernel both point to -- the
question this script (and `--profile`'s instruction-level check) answers is whether *this*
example's own run independently confirms it on real hardware. `nc_matmul` also has an FP8-only
`perf_mode=matmul_perf_mode.double_row` ("FP8 double performance mode") exclusive to trn2/trn3,
which is what that production kernel uses for its throughput -- this script's basic (non-
`double_row`) mode is enough to answer "does trn2 run an FP8 matmul at all", so it does not
exercise `double_row` itself.

`neuron-nki-writing`'s own `nki.execute` example is followed for running a `@nki.jit` kernel on
`numpy` inputs: `nki.execute(kernel, *args)`, which "[c]ompiles ... into a NEFF ... and executes
it on hardware" directly, without a framework -- not the `mode="simulation"` the NKI ISA test
suite uses in CI, and not routed through `torchao`/`torch_neuronx` at all. Casting a loaded fp32
tile to the float8 dtype follows `nki.api.shared.md`'s "Type Casting" section: `nisa.tensor_copy`
performs the cast through an implicit fp32 intermediate when `src`/`dst` dtypes differ --
`NkiTensor` has no `.astype()` method (an earlier version of this script tried that and got
`AttributeError: 'NkiTensor' object has no attribute 'astype'` on the real run). `nc_matmul`'s
real signature is `nc_matmul(dst, stationary, moving, ...)` -- it writes into `dst` in place
and computes `dst = stationary.T @ moving`, it does not return the product; an earlier version
called `nisa.nc_matmul(lhs, rhs)` (2 positional args) and got `TypeError: nc_matmul() missing 1
required positional argument: 'moving'` on the real run, because that call bound `lhs` to `dst`
and `rhs` to `stationary`, leaving `moving` unset. Fixed by declaring a PSUM `dst` tile and
copying PSUM -> SBUF before the HBM store, matching `api-nki-isa-tensor.md`'s own
`nc_matmul_accumulate_kernel` example exactly.

With `--profile`, every dtype that runs is also profiled per `neuron-nki-profiling` +
`neuron-nki-profile-querying` + `neuron-explorer-profile-schema`: `NEURON_RT_INSPECT_*` env vars
make the runtime dump the NEFF; `neuron-explorer capture` replays it and records an NTFF trace;
`neuron-explorer view --ingest-only` ingests both into the `Instruction` parquet table, whose
`src1_dtype`/`src2_dtype` columns are, per the schema (`neuron-explorer view
--show-profile-schema`), "decoded from [the] instruction's ISA representation" of the compiled
MATMUL instruction's stationary/moving operands -- i.e. the dtype the Tensor Engine's own
instruction encoding says it multiplied in, one level below the StableHLO this example's other
evidence (`fsdp2_precision.py`'s `_capture_dispatch_debug_log`) reaches. If this instruction-level
step fails or the table doesn't have the rows, that is recorded explicitly rather than assumed.

  python3 nki_fp8_matmul_check.py --result-file /work/matmul-result.json --profile
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

NEFF_GLOB_EXCLUDE = "neffs"  # the runtime's own barrier_*.neff lives under an "neffs/" subdir


def run_matmul(float8_dtype_name: str, m: int, k: int, n: int, output_dir: str = None):
    """Compiles and runs one (m, k) @ (k, n) matmul on real trn2 hardware with `lhs`/`rhs`
    cast to `float8_dtype_name` NKI tiles, PSUM accumulation in fp32. Returns a dict with
    `ran`, `max_abs_error`, `mean_rel_error`, `seconds`, `shape`, and (if `output_dir` was set
    and the run succeeded) `neff_path` -- the NEFF this run's kernel compiled to, for `--profile`
    to hand to `neuron-explorer` afterward."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    float8_dtype = {"float8_e4m3": nl.float8_e4m3, "float8_e4m3fn": nl.float8_e4m3fn,
                     "float8_e5m2": nl.float8_e5m2}[float8_dtype_name]

    @nki.jit
    def fp8_matmul_kernel(lhs_hbm, rhs_hbm):
        out = nl.ndarray([m, n], dtype=nl.float32, buffer=nl.shared_hbm)
        lhs_fp32 = nl.load(lhs_hbm)
        rhs_fp32 = nl.load(rhs_hbm)
        # Cast through nisa.tensor_copy (nki.api.shared.md "Type Casting"): the engine casts
        # fp32 -> float8_dtype via an implicit fp32 intermediate because dst's declared dtype
        # differs from src's. NkiTensor has no .astype(); this is the documented way to cast.
        lhs = nl.ndarray(lhs_fp32.shape, dtype=float8_dtype, buffer=nl.sbuf)
        rhs = nl.ndarray(rhs_fp32.shape, dtype=float8_dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lhs, src=lhs_fp32)
        nisa.tensor_copy(dst=rhs, src=rhs_fp32)
        # nc_matmul's real signature (api-nki-isa-tensor.md) is
        # nc_matmul(dst, stationary, moving, ...) -- it writes into dst in place and computes
        # dst = stationary.T @ moving; it does not return the product. An earlier version of
        # this script called nisa.nc_matmul(lhs, rhs) (only 2 positional args) and got
        # "nc_matmul() missing 1 required positional argument: 'moving'" on the real run, because
        # that call bound lhs to dst and rhs to stationary, leaving moving unset. Keyword args
        # and the PSUM-dst/SBUF-copy shape below match micro-benchmarks/nki-workshop's own
        # `matmul_rate` kernel (a real, trn2-hardware-measured FP8 nc_matmul, ~144-240 TFLOPS
        # with perf_mode=double_row) as closely as this forward-only, non-looped check allows.
        psum = nl.ndarray([m, n], dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=psum, stationary=lhs, moving=rhs)
        # Copy PSUM -> SBUF before storing to HBM, matching both NAD's own documented
        # nc_matmul_accumulate_kernel example and nki-workshop's matmul_rate (neither stores
        # directly from PSUM to HBM).
        out_sb = nl.ndarray([m, n], dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out_sb, src=psum, engine=nisa.engine.vector)
        nl.store(out, value=out_sb)
        return out

    rng = np.random.default_rng(0)
    # Small values: float8_e4m3's native Neuron range is +/-240 (narrower than OCP e4m3fn's
    # +/-448); keeping inputs in [-2, 2] keeps every dtype in range so the three runs are
    # comparable and the error measured is quantization + matmul error, not overflow.
    lhs = (rng.standard_normal((k, m), dtype=np.float32) * 0.5)
    rhs = (rng.standard_normal((k, n), dtype=np.float32) * 0.5)

    t0 = time.time()
    # nki.execute(kernel, *args): the documented entry point for running a @nki.jit kernel on
    # numpy inputs (nki-docs api-nki-tools.md) -- specializes it into a NEFF and executes it on
    # hardware, same effect as calling the decorated function directly but the written form this
    # example's two authoring skills (neuron-nki-writing, neuron-nki-docs) both show.
    out = np.asarray(nki.execute(fp8_matmul_kernel, lhs, rhs))
    seconds = time.time() - t0

    ref = lhs.astype(np.float32).T @ rhs.astype(np.float32)
    err = np.abs(out - ref)
    rel = (err / (np.abs(ref) + 1e-3)).mean()
    result = {"ran": True, "max_abs_error": float(err.max()), "mean_rel_error": float(rel),
              "seconds": round(seconds, 3), "shape": list(out.shape)}
    if output_dir:
        neffs = [p for p in glob.glob(os.path.join(output_dir, "**", "neff_*.neff"), recursive=True)
                 if NEFF_GLOB_EXCLUDE not in p]
        result["neff_path"] = max(neffs, key=os.path.getmtime) if neffs else None
    return result


def profile_matmul_instruction_dtype(neff_path: str, profile_dir: str, display_name: str) -> dict:
    """Runs the neuron-nki-profiling + neuron-nki-profile-querying workflow on one NEFF: capture
    an NTFF trace with `neuron-explorer capture`, ingest both into parquet with `neuron-explorer
    view --ingest-only`, then read the `Instruction` table's MATMUL rows. `src1_dtype`/
    `src2_dtype` (per `neuron-explorer view --show-profile-schema`: "decoded from [the]
    instruction's ISA representation", stationary/moving operand respectively) are the
    instruction-level dtype evidence -- what the compiled MATMUL instruction's own encoding says,
    not what any Python-level wrapper or StableHLO text claims. Every step that can fail (the
    `neuron-explorer` CLI, an empty/missing table, pandas/pyarrow being unavailable) is caught and
    turned into an explicit `profiled: False` + `reason`, never silently treated as confirmation."""
    os.makedirs(profile_dir, exist_ok=True)
    ntff_path = os.path.join(profile_dir, "profile.ntff")

    def run(cmd, **kw):
        return subprocess.run(cmd, capture_output=True, text=True, timeout=180, **kw)

    cap = run(["neuron-explorer", "capture", "-n", neff_path, "-s", ntff_path,
               "--profile-nth-exec=1", "--enable-dge-notifs"])
    if cap.returncode != 0:
        return {"profiled": False, "reason": f"neuron-explorer capture failed: {cap.stderr[-800:]}"}
    ntffs = sorted(glob.glob(os.path.join(profile_dir, "*.ntff")), key=os.path.getmtime)
    if not ntffs:
        return {"profiled": False, "reason": "capture reported success but wrote no .ntff file"}
    ntff_path = ntffs[-1]

    data_path = os.path.join(profile_dir, "ne-data")
    view = run(["neuron-explorer", "view", "-n", neff_path, "-s", ntff_path,
                "--data-path", data_path, "--display-name", display_name, "--ingest-only"])
    if view.returncode != 0:
        return {"profiled": False, "reason": f"neuron-explorer view --ingest-only failed: {view.stderr[-800:]}"}

    instruction_parquet = os.path.join(data_path, "profiles", "global", f"{display_name}@latest",
                                        "Instruction.parquet")
    if not os.path.exists(instruction_parquet):
        return {"profiled": False, "reason": f"no Instruction.parquet at {instruction_parquet} after ingest"}

    try:
        import pandas as pd
    except ImportError as e:
        return {"profiled": False, "reason": f"pandas unavailable to read the parquet: {e}"}

    try:
        inst = pd.read_parquet(instruction_parquet)
    except Exception as e:  # noqa: BLE001 -- a broken/short parquet read is evidence too
        return {"profiled": False, "reason": f"failed to read Instruction.parquet: {e}"}

    matmul = inst[inst["opcode"] == "MATMUL"] if "opcode" in inst.columns else inst.iloc[0:0]
    if matmul.empty:
        return {"profiled": True, "matmul_instruction_count": 0,
                "reason": "ingested successfully but the Instruction table has no MATMUL rows"}
    dtype_pairs = (matmul[["src1_dtype", "src2_dtype"]].astype(str).value_counts().reset_index()
                   if {"src1_dtype", "src2_dtype"}.issubset(matmul.columns) else None)
    return {"profiled": True, "matmul_instruction_count": int(len(matmul)),
            "src1_src2_dtype_counts": (dtype_pairs.to_dict("records") if dtype_pairs is not None
                                        else None),
            "reason": None if dtype_pairs is not None else
            "MATMUL rows exist but src1_dtype/src2_dtype columns are absent in this schema version"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, default=128)
    p.add_argument("--k", type=int, default=128)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--result-file", default=os.environ.get("RL_RESULT_FILE", ""))
    p.add_argument("--profile", action="store_true",
                    help="also capture an NTFF per successful dtype and read the MATMUL "
                         "instruction's own src1_dtype/src2_dtype out of neuron-explorer's "
                         "Instruction parquet table")
    p.add_argument("--profile-root", default="/work/nki-profile")
    a = p.parse_args()

    results = {}
    for dtype_name in ("float8_e4m3", "float8_e4m3fn", "float8_e5m2"):
        output_dir = os.path.join(a.profile_root, dtype_name, "neff-output") if a.profile else None
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            os.environ["NEURON_RT_INSPECT_ENABLE"] = "1"
            os.environ["NEURON_RT_INSPECT_DEVICE_PROFILE"] = "1"
            os.environ["NEURON_RT_INSPECT_OUTPUT_DIR"] = output_dir
        print(f"[MATMUL] compiling+running nc_matmul({a.m}x{a.k} @ {a.k}x{a.n}) as {dtype_name} "
              f"on this pod's real NeuronDevice ...", flush=True)
        try:
            result = run_matmul(dtype_name, a.m, a.k, a.n, output_dir=output_dir)
            print(f"[MATMUL] {dtype_name}: ran, output {result['shape']}, "
                  f"max_abs_err={result['max_abs_error']:.4f} mean_rel_err={result['mean_rel_error']:.4f} "
                  f"seconds={result['seconds']:.2f}", flush=True)
            if a.profile and result.get("neff_path"):
                print(f"[MATMUL] {dtype_name}: profiling NEFF {result['neff_path']} ...", flush=True)
                result["instruction_level_evidence"] = profile_matmul_instruction_dtype(
                    result["neff_path"], os.path.join(a.profile_root, dtype_name, "profile"), dtype_name)
                print(f"[MATMUL] {dtype_name}: instruction_level_evidence="
                      f"{result['instruction_level_evidence']}", flush=True)
            elif a.profile:
                result["instruction_level_evidence"] = {"profiled": False,
                                                          "reason": "no NEFF found under NEURON_RT_INSPECT_OUTPUT_DIR"}
            results[dtype_name] = result
        except Exception as e:  # noqa: BLE001 -- the exception is the evidence for this dtype
            print(f"[MATMUL] {dtype_name}: raised {type(e).__name__}: {e}", flush=True)
            results[dtype_name] = {"ran": False, "error_type": type(e).__name__, "error_message": str(e)[:2000]}

    if a.result_file:
        try:
            import torch_neuronx
            platform_target = torch_neuronx.utils.get_platform_target()
        except Exception:  # noqa: BLE001 -- best-effort; absence does not invalidate the matmul result
            platform_target = "unknown"
        instr_evidence = {k: v.get("instruction_level_evidence") for k, v in results.items()
                           if v.get("instruction_level_evidence") is not None}
        out = {"platform_target": platform_target, "shape": {"m": a.m, "k": a.k, "n": a.n}, "dtypes": results,
               "checks": {"any_fp8_dtype_ran_on_trn2": any(r.get("ran") for r in results.values()),
                          "profiling_requested": a.profile,
                          "any_dtype_got_instruction_level_evidence": any(
                              v.get("profiled") and v.get("src1_src2_dtype_counts") for v in instr_evidence.values())
                          if a.profile else None}}
        with open(a.result_file, "w") as f:
            json.dump(out, f)
    print("[DONE] nki_fp8_matmul_check finished every dtype", flush=True)


if __name__ == "__main__":
    main()
