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
make the runtime dump the NEFF. These are set once before the loop, not per dtype -- a real
run showed the native runtime reads `NEURON_RT_INSPECT_OUTPUT_DIR` once, at its first
initialization in this process, and ignores every later `os.environ` re-assignment, so every
dtype's NEFF actually landed in the *first* dtype's own per-dtype directory; `newest_neffs`
instead snapshots the one shared directory before and after each dtype's run and takes
whichever file is new. `neuron-explorer capture` replays the found NEFF and records an NTFF trace;
`neuron-explorer view --ingest-only` ingests both into the `Instruction` parquet table, whose
`src1_dtype`/`src2_dtype` columns are, per the schema (`neuron-explorer view
--show-profile-schema`), "decoded from [the] instruction's ISA representation" of the compiled
MATMUL instruction's stationary/moving operands -- i.e. the dtype the Tensor Engine's own
instruction encoding says it multiplied in, one level below the StableHLO this example's other
evidence (`fsdp2_precision.py`'s `_capture_dispatch_debug_log`) reaches. If this instruction-level
step fails or the table doesn't have the rows, that is recorded explicitly rather than assumed.

A real run showed `neuron-explorer capture` cannot run in the *same process* that called
`nki.execute`: it failed with `NRT:nrt_allocate_neuron_cores Logical Neuron Core(s) not
available - Requested:4 Available:0 (cores busy)` -- the NKI runtime's own session, opened by
this process's `nki.execute` calls, keeps all 4 logical NeuronCores of this trn2.3xlarge
reserved for as long as this process is alive, so `capture` (a separate child process it then
tries to launch) can never get any cores while its parent still holds them. Fixed with a
two-phase split, both phases invoked by the Job's own command, not by this script re-executing
itself: phase 1 (plain `--profile`) runs every dtype's matmul, writes the result file, and
writes `--capture-plan` (NEFF path per dtype) -- then this process exits, releasing all 4
cores. Phase 2 (`--capture-only`) is a fresh process with no NKI session of its own; it reads
`--capture-plan` and merges `instruction_level_evidence` into the already-written result file.

  python3 nki_fp8_matmul_check.py --result-file /work/matmul-result.json --profile \
      --capture-plan /work/nki-profile/capture-plan.json
  python3 nki_fp8_matmul_check.py --result-file /work/matmul-result.json --capture-only \
      --capture-plan /work/nki-profile/capture-plan.json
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


def newest_neffs(search_dir: str) -> set:
    """All `neff_*.neff` paths under `search_dir` right now (excluding the runtime's own
    `neffs/barrier_*.neff`). The real run showed `NEURON_RT_INSPECT_OUTPUT_DIR` is read once by
    the native runtime at its first initialization in this process and ignored on every later
    re-assignment in `os.environ` -- re-pointing it per dtype silently kept writing every dtype's
    NEFF under the *first* dtype's directory, so the second and third dtypes' own `output_dir`
    glob found nothing. `main()` now sets this env var once, before the loop, and identifies
    each dtype's own NEFF as the file(s) that appear here that were not present just before that
    dtype's `nki.execute` call, rather than relying on which directory it lands in."""
    if not search_dir or not os.path.isdir(search_dir):
        return set()
    return {p for p in glob.glob(os.path.join(search_dir, "**", "neff_*.neff"), recursive=True)
            if NEFF_GLOB_EXCLUDE not in p}


def run_matmul(float8_dtype_name: str, m: int, k: int, n: int):
    """Compiles and runs one (m, k) @ (k, n) matmul on real trn2 hardware with `lhs`/`rhs`
    cast to `float8_dtype_name` NKI tiles, PSUM accumulation in fp32. Returns a dict with
    `ran`, `max_abs_error`, `mean_rel_error`, `seconds`, `shape`. Finding this run's own NEFF
    (for `--profile` to hand to `neuron-explorer`) is the caller's job -- see `newest_neffs`."""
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

    # nki.execute(kernel, *args): the documented entry point for running a @nki.jit kernel on
    # numpy inputs (nki-docs api-nki-tools.md) -- specializes it into a NEFF and executes it on
    # hardware, same effect as calling the decorated function directly but the written form this
    # example's two authoring skills (neuron-nki-writing, neuron-nki-docs) both show. Called
    # twice, discarding the first result: neuron-nki-profiling's own troubleshooting section
    # says a profile of the 1st execution comes back empty/minimal ("Use --profile-nth-exec=2
    # to skip warmup execution") -- confirmed on the real run (ingest reported success but wrote
    # no Instruction.parquet at --profile-nth-exec=1). A 2nd execution of the same NEFF exists
    # for profile_matmul_instruction_dtype's --profile-nth-exec=2 to select.
    nki.execute(fp8_matmul_kernel, lhs, rhs)
    t0 = time.time()
    out = np.asarray(nki.execute(fp8_matmul_kernel, lhs, rhs))
    seconds = time.time() - t0

    ref = lhs.astype(np.float32).T @ rhs.astype(np.float32)
    err = np.abs(out - ref)
    rel = (err / (np.abs(ref) + 1e-3)).mean()
    return {"ran": True, "max_abs_error": float(err.max()), "mean_rel_error": float(rel),
            "seconds": round(seconds, 3), "shape": list(out.shape)}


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

    def cli_failure(label: str, p) -> dict:
        # neuron-explorer's own real failure text is not reliably at the tail of stderr -- a
        # real run showed the last ~800 chars of stderr on a *failed* `capture` call was just an
        # `nrt_infodump` env-var dump (benign, logged regardless of outcome), which hid the
        # actual reason. Report returncode plus the head of both streams (where CLI tools
        # usually put the actual error) and the tail (where a traceback usually ends).
        head = (p.stdout[:1500] + "|STDERR:" + p.stderr[:1500]).strip()
        tail = (p.stdout[-500:] + "|STDERR_TAIL:" + p.stderr[-500:]).strip()
        return {"profiled": False,
                "reason": f"{label} failed (returncode={p.returncode}): head={head!r} tail={tail!r}"}

    # --profile-nth-exec=2, not 1: neuron-nki-profiling's troubleshooting section recommends it
    # to "skip warmup execution" -- confirmed on the real run (exec=1 ingested with returncode 0
    # but wrote no Instruction.parquet, i.e. "empty or minimal profile data", exactly what that
    # section describes). run_matmul now executes the kernel twice so a 2nd execution exists.
    cap = run(["neuron-explorer", "capture", "-n", neff_path, "-s", ntff_path,
               "--profile-nth-exec=2", "--enable-dge-notifs"])
    if cap.returncode != 0:
        return cli_failure("neuron-explorer capture", cap)
    ntffs = sorted(glob.glob(os.path.join(profile_dir, "*.ntff")), key=os.path.getmtime)
    if not ntffs:
        return {"profiled": False, "reason": "capture reported success but wrote no .ntff file"}
    ntff_path = ntffs[-1]

    data_path = os.path.join(profile_dir, "ne-data")
    view = run(["neuron-explorer", "view", "-n", neff_path, "-s", ntff_path,
                "--data-path", data_path, "--display-name", display_name, "--ingest-only"])
    if view.returncode != 0:
        return cli_failure("neuron-explorer view --ingest-only", view)

    # Not a single Instruction.parquet: a real run's directory listing showed this installed
    # neuron-explorer shards some tables into Instruction_<N>.parquet (also seen: DmaPacket_1,
    # Flow_0..Flow_8, HbmUsage_0/1) while others (Summary, Metadata) stay a single file --
    # Instruction.parquet with no suffix never existed even though ingest returned 0 both times.
    latest_dir = os.path.join(data_path, "profiles", "global", f"{display_name}@latest")
    instruction_parquets = sorted(glob.glob(os.path.join(latest_dir, "Instruction*.parquet")))
    if not instruction_parquets:
        tree = sorted(glob.glob(os.path.join(data_path, "**", "*"), recursive=True))[:200]
        return {"profiled": False,
                "reason": f"no Instruction*.parquet under {latest_dir} after ingest; "
                          f"view --ingest-only stdout={view.stdout[:1500]!r}; "
                          f"files actually under data_path={tree}"}

    try:
        import pandas as pd
    except ImportError as e:
        return {"profiled": False, "reason": f"pandas unavailable to read the parquet: {e}"}

    try:
        inst = pd.concat([pd.read_parquet(p) for p in instruction_parquets], ignore_index=True)
    except Exception as e:  # noqa: BLE001 -- a broken/short parquet read is evidence too
        return {"profiled": False, "reason": f"failed to read {instruction_parquets}: {e}"}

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


def run_all_dtypes(a) -> None:
    """Phase 1: compile+run every dtype's matmul on this process's own NKI session. If
    `a.profile`, also records each dtype's NEFF path (via `newest_neffs` snapshots) into
    `a.capture_plan` for phase 2 to pick up -- `neuron-explorer capture` cannot run inside this
    same process (see module docstring: it keeps all 4 logical NeuronCores reserved until this
    process exits), so `instruction_level_evidence` is intentionally left absent here."""
    neff_dir = os.path.join(a.profile_root, "neff-output") if a.profile else None
    if neff_dir:
        os.makedirs(neff_dir, exist_ok=True)
        os.environ["NEURON_RT_INSPECT_ENABLE"] = "1"
        os.environ["NEURON_RT_INSPECT_DEVICE_PROFILE"] = "1"
        os.environ["NEURON_RT_INSPECT_OUTPUT_DIR"] = neff_dir

    results = {}
    capture_plan = {}
    for dtype_name in ("float8_e4m3", "float8_e4m3fn", "float8_e5m2"):
        neffs_before = newest_neffs(neff_dir)
        print(f"[MATMUL] compiling+running nc_matmul({a.m}x{a.k} @ {a.k}x{a.n}) as {dtype_name} "
              f"on this pod's real NeuronDevice ...", flush=True)
        try:
            result = run_matmul(dtype_name, a.m, a.k, a.n)
            print(f"[MATMUL] {dtype_name}: ran, output {result['shape']}, "
                  f"max_abs_err={result['max_abs_error']:.4f} mean_rel_err={result['mean_rel_error']:.4f} "
                  f"seconds={result['seconds']:.2f}", flush=True)
            if a.profile:
                new_neffs = newest_neffs(neff_dir) - neffs_before
                neff_path = max(new_neffs, key=os.path.getmtime) if new_neffs else None
                result["neff_path"] = neff_path
                if neff_path:
                    capture_plan[dtype_name] = {
                        "neff_path": neff_path,
                        "profile_dir": os.path.join(a.profile_root, dtype_name, "profile")}
                else:
                    capture_plan[dtype_name] = {
                        "neff_path": None,
                        "reason": f"no new NEFF appeared under {neff_dir} for this dtype's run "
                                  f"({len(neffs_before)} NEFF(s) existed before, "
                                  f"{len(newest_neffs(neff_dir))} after)"}
            results[dtype_name] = result
        except Exception as e:  # noqa: BLE001 -- the exception is the evidence for this dtype
            print(f"[MATMUL] {dtype_name}: raised {type(e).__name__}: {e}", flush=True)
            results[dtype_name] = {"ran": False, "error_type": type(e).__name__, "error_message": str(e)[:2000]}
            if a.profile:
                capture_plan[dtype_name] = {"neff_path": None, "reason": f"{type(e).__name__}: {e}"}

    if a.profile and a.capture_plan:
        os.makedirs(os.path.dirname(a.capture_plan) or ".", exist_ok=True)
        with open(a.capture_plan, "w") as f:
            json.dump(capture_plan, f)
        print(f"[MATMUL] wrote capture plan ({len(capture_plan)} dtype(s)) to {a.capture_plan}", flush=True)

    if a.result_file:
        try:
            import torch_neuronx
            platform_target = torch_neuronx.utils.get_platform_target()
        except Exception:  # noqa: BLE001 -- best-effort; absence does not invalidate the matmul result
            platform_target = "unknown"
        out = {"platform_target": platform_target, "shape": {"m": a.m, "k": a.k, "n": a.n}, "dtypes": results,
               "checks": {"any_fp8_dtype_ran_on_trn2": any(r.get("ran") for r in results.values()),
                          "profiling_requested": a.profile,
                          "any_dtype_got_instruction_level_evidence": False if a.profile else None}}
        with open(a.result_file, "w") as f:
            json.dump(out, f)
    print("[DONE] nki_fp8_matmul_check finished every dtype (phase 1: matmul)", flush=True)


def run_capture_only(a) -> None:
    """Phase 2: a fresh process (no NKI session of its own, so it can actually get NeuronCores)
    that reads phase 1's `--capture-plan` and merges `instruction_level_evidence` into the
    already-written `--result-file`. See module docstring for why this cannot be phase 1's own
    subprocess call instead."""
    with open(a.capture_plan) as f:
        plan = json.load(f)
    with open(a.result_file) as f:
        out = json.load(f)

    for dtype_name, entry in plan.items():
        if dtype_name not in out.get("dtypes", {}):
            continue
        neff_path = entry.get("neff_path")
        if neff_path:
            print(f"[CAPTURE] {dtype_name}: profiling NEFF {neff_path} ...", flush=True)
            evidence = profile_matmul_instruction_dtype(neff_path, entry["profile_dir"], dtype_name)
        else:
            evidence = {"profiled": False, "reason": entry.get("reason", "no NEFF recorded in the capture plan")}
        print(f"[CAPTURE] {dtype_name}: instruction_level_evidence={evidence}", flush=True)
        out["dtypes"][dtype_name]["instruction_level_evidence"] = evidence

    out.setdefault("checks", {})["any_dtype_got_instruction_level_evidence"] = any(
        v.get("instruction_level_evidence", {}).get("profiled") and
        v.get("instruction_level_evidence", {}).get("src1_src2_dtype_counts")
        for v in out.get("dtypes", {}).values() if isinstance(v, dict))
    with open(a.result_file, "w") as f:
        json.dump(out, f)
    print("[DONE] nki_fp8_matmul_check finished every dtype (phase 2: capture)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, default=128)
    p.add_argument("--k", type=int, default=128)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--result-file", default=os.environ.get("RL_RESULT_FILE", ""))
    p.add_argument("--profile", action="store_true",
                    help="also capture an NTFF per successful dtype and read the MATMUL "
                         "instruction's own src1_dtype/src2_dtype out of neuron-explorer's "
                         "Instruction parquet table (phase 1 only -- writes --capture-plan "
                         "for a separate --capture-only process to act on; see module docstring)")
    p.add_argument("--profile-root", default="/work/nki-profile")
    p.add_argument("--capture-plan", default="/work/nki-profile/capture-plan.json")
    p.add_argument("--capture-only", action="store_true",
                    help="phase 2: skip the matmul entirely, read --capture-plan (written by a "
                         "prior --profile run) and merge instruction_level_evidence into "
                         "--result-file. Must run as its own fresh process -- see module docstring")
    a = p.parse_args()

    if a.capture_only:
        run_capture_only(a)
    else:
        run_all_dtypes(a)


if __name__ == "__main__":
    main()
