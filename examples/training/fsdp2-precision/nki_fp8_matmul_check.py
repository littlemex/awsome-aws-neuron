"""Does the trn2 chip itself execute an FP8 matmul? A forward-only NKI check, independent of
any training framework.

Every "FP8 training" path in this example's other script (torchao `Float8Linear`/`MXFP8Linear`)
is gated in Python by a platform-target string check (`torch_neuronx.utils.get_platform_target
().startswith("trn3")`) before it ever reaches the compiler -- so a `ValueError` from one of
those paths says a library chose not to try, not that the hardware refused. This script skips
that gate and asks the compiler and the Tensor Engine directly: compile and run one
`nisa.nc_matmul` whose operands are `float8_e4m3` (and, for comparison, `float8_e5m2`)
NKI tiles, with `platform_target="trn2"`, pinned to a real NeuronCore (`mode=None`, i.e. not
the `"simulation"` mode used by the NKI test suite in CI).

  python3 nki_fp8_matmul_check.py --result-file /work/matmul-result.json
"""

import argparse
import json
import os
import time

import numpy as np


def run_matmul(float8_dtype_name: str, m: int, k: int, n: int):
    """Compiles and runs one (m, k) @ (k, n) matmul on real trn2 hardware with `lhs`/`rhs`
    cast to `float8_dtype_name` NKI tiles, PSUM accumulation in fp32. Returns
    (max_abs_error_vs_fp32_reference, relative_error, seconds, device_name)."""
    import neuronxcc.nki as nki
    import neuronxcc.nki.isa as nisa
    import neuronxcc.nki.language as nl

    float8_dtype = {"float8_e4m3": nl.float8_e4m3, "float8_e4m3fn": nl.float8_e4m3fn,
                     "float8_e5m2": nl.float8_e5m2}[float8_dtype_name]

    @nki.jit(platform_target="trn2")
    def fp8_matmul_kernel(lhs_hbm, rhs_hbm):
        out = nl.ndarray([m, n], dtype=nl.float32, buffer=nl.shared_hbm)
        lhs = nl.load(lhs_hbm).astype(float8_dtype)
        rhs = nl.load(rhs_hbm).astype(float8_dtype)
        psum = nisa.nc_matmul(lhs, rhs)
        nl.store(out, value=psum)
        return out

    rng = np.random.default_rng(0)
    # Small values: float8_e4m3's native Neuron range is +/-240 (narrower than OCP e4m3fn's
    # +/-448); keeping inputs in [-2, 2] keeps every dtype in range so the three runs are
    # comparable and the error measured is quantization + matmul error, not overflow.
    lhs = (rng.standard_normal((k, m), dtype=np.float32) * 0.5)
    rhs = (rng.standard_normal((k, n), dtype=np.float32) * 0.5)

    t0 = time.time()
    out = np.asarray(fp8_matmul_kernel(lhs, rhs))
    seconds = time.time() - t0

    ref = lhs.astype(np.float32).T @ rhs.astype(np.float32)
    err = np.abs(out - ref)
    rel = (err / (np.abs(ref) + 1e-3)).mean()
    return float(err.max()), float(rel), seconds, out.shape


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, default=128)
    p.add_argument("--k", type=int, default=128)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--result-file", default=os.environ.get("RL_RESULT_FILE", ""))
    a = p.parse_args()

    results = {}
    for dtype_name in ("float8_e4m3", "float8_e4m3fn", "float8_e5m2"):
        print(f"[MATMUL] compiling+running nc_matmul({a.m}x{a.k} @ {a.k}x{a.n}) as {dtype_name} "
              f"on platform_target=trn2 ...", flush=True)
        try:
            max_err, rel_err, seconds, shape = run_matmul(dtype_name, a.m, a.k, a.n)
            print(f"[MATMUL] {dtype_name}: ran, output {shape}, max_abs_err={max_err:.4f} "
                  f"mean_rel_err={rel_err:.4f} seconds={seconds:.2f}", flush=True)
            results[dtype_name] = {"ran": True, "max_abs_error": max_err, "mean_rel_error": rel_err,
                                    "seconds": round(seconds, 3)}
        except Exception as e:  # noqa: BLE001 -- the exception is the evidence for this dtype
            print(f"[MATMUL] {dtype_name}: raised {type(e).__name__}: {e}", flush=True)
            results[dtype_name] = {"ran": False, "error_type": type(e).__name__, "error_message": str(e)[:2000]}

    if a.result_file:
        out = {"platform_target": "trn2", "shape": {"m": a.m, "k": a.k, "n": a.n}, "dtypes": results,
               "checks": {"any_fp8_dtype_ran_on_trn2": any(r.get("ran") for r in results.values())}}
        with open(a.result_file, "w") as f:
            json.dump(out, f)
    print("[DONE] nki_fp8_matmul_check finished every dtype")


if __name__ == "__main__":
    main()
