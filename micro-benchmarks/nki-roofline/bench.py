"""Cases, NEFF build, profile extraction and the result file of the NKI roofline micro-benchmark.

  python3 bench.py cases                         list the cases, one "name" per line
  python3 bench.py build <workdir> <name>        compile one case to <workdir>/<name>/kernel.neff (inside the image)
  python3 bench.py extract <dir>                 t.json + s.json of one capture in <dir> -> compact.json (on the host)
  python3 bench.py report <workdir> <meta.json> <result.json>   median of the captures, checks, passed

Every case runs on one logical NeuronCore (LNC=2, two NeuronCore-v3) with grid [2]; both programs do the same work.
Each case is (kernel, environment for the kernel, expected counts). The environment is set inside a fresh container,
so nothing from the host environment reaches the kernel. Only the standard library is used outside the image.
"""
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
H = 8192  # model width of the expert and of the elementwise kernels


def _cases() -> dict:
    """name -> (kernel, environment, expected profile counts). The counts prove that the work was not optimised away:
    matmul_instruction_count covers both programs, hbm_read_bytes is the 32 MiB per program that the DMA cases read."""
    c = {"nop": ("prim", {"PRIM": "nop"}, {})}
    for s in (512, 2048, 8192):
        for q in (1, 2):
            c[f"dma_s{s}_q{q}"] = ("prim", {"PRIM": "dma", "S": s, "Q": q}, {"hbm_read_bytes": 2 * (32 << 20)})
    for dt in ("bf16", "fp8"):
        for cols in (128, 512):
            for tb in (1, 128):
                c[f"mm_{dt}_tb{tb}_c{cols}"] = ("prim", {"PRIM": "mm", "DT": dt, "TB": tb, "COLS": cols}, {"matmul_instruction_count": 2 * 512})
    for op in ("relu", "silu", "gelu", "exp", "square"):
        c[f"act_{op}_sbuf"] = ("prim", {"PRIM": "act", "OP": op, "SRC": "sbuf"}, {})
    c["act_relu_psum"] = ("prim", {"PRIM": "act", "OP": "relu", "SRC": "psum"}, {})
    for dt in ("fp32", "bf16"):
        c[f"vec_{dt}"] = ("prim", {"PRIM": "vec", "DT": dt}, {})
    for mode in ("fused", "hbm"):
        c[f"fuse_{mode}_tb128"] = ("prim", {"PRIM": "fuse", "MODE": mode, "TB": 128}, {"matmul_instruction_count": 2 * 64})
    for mode in ("mm", "act", "both"):
        c[f"par_{mode}"] = ("prim", {"PRIM": "par", "MODE": mode}, {"matmul_instruction_count": 2 * 256} if mode != "act" else {})
    for dt in ("fp32", "bf16"):
        c[f"rms_{dt}_tb128"] = ("prim", {"PRIM": "rms", "DT": dt, "TB": 128}, {})
    for layout in ("tok", "ch"):
        for tb in (1, 128):
            c[f"rgate_{layout}_fp32_tb{tb}"] = ("prim", {"PRIM": "rgate", "DT": "fp32", "TB": tb, "LAYOUT": layout}, {})
    c["rgate_ch_fused_fp32_tb1"] = ("prim", {"PRIM": "rgate", "DT": "fp32", "TB": 1, "LAYOUT": "ch", "FUSE": 1}, {})
    for act, inter in (("relu2", 4096), ("swiglu", 4096), ("swiglu", 2816)):
        for tb in (1, 128):
            c[f"expert_{act}_i{inter}_tb{tb}"] = ("expert", {"EXP_ACT": act, "I": inter, "TB": tb}, {})
    for load in ("noload", "thin"):
        c[f"expert_relu2_i4096_tb128_{load}"] = ("expert", {"EXP_ACT": "relu2", "I": 4096, "TB": 128, "EXP_LOAD": load}, {})
    tuned = {"EXP_Q": "sync", "EXP_CHUNK": 1, "EXP_UPRUN": 8192, "EXP_DNB": 4}
    for tb in (1, 128):
        c[f"expert_relu2_i4096_tb{tb}_tuned"] = ("expert", {"EXP_ACT": "relu2", "I": 4096, "TB": tb, **tuned}, {})
    return c


CASES = _cases()


def build(workdir: str, name: str) -> None:
    kind, env, _ = CASES[name]
    for k, v in env.items():
        os.environ[k] = str(v)
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    sys.path.insert(0, os.path.join(HERE, "kernels"))
    import ml_dtypes
    import nki
    import numpy as np
    from nki.framework.compiled import StandaloneKernel
    d = os.path.join(workdir, name)
    os.makedirs(d, exist_ok=True)
    if kind == "prim":
        from primitives import prim as fn
        args = dict(a=np.zeros(((128 << 20) // 4096, 4096), dtype=np.uint8), b=np.zeros((256, 512), dtype=np.float32))
    else:
        from expert import expert as fn
        inter, tb = int(env["I"]), int(env["TB"])
        rng = np.random.default_rng(0)
        args = dict(x=(rng.standard_normal((tb, H)) * 0.1).astype(ml_dtypes.bfloat16),
                    up=rng.integers(0, 120, (H, inter), dtype=np.uint8), gate=rng.integers(0, 120, (H, inter), dtype=np.uint8),
                    down=rng.integers(0, 120, (inter, H), dtype=np.uint8))
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", artifacts_dir=d)
    os.chdir(d)
    try:
        k[2](**args)
    except ImportError:
        pass  # the NEFF is written before the call needs the runtime, which the build image does not have
    ok = os.path.exists(os.path.join(d, "kernel.neff"))
    print(("[OK] " if ok else "[ERROR] no NEFF for ") + name, flush=True)
    sys.exit(0 if ok else 1)


METRICS = ["total_exec_time", "hbm_read_bytes", "tensor_engine_active_time_percent", "scalar_engine_active_time_percent",
           "vector_engine_active_time_percent", "dma_active_time_percent", "matmul_instruction_count"]


def extract(d: str) -> None:
    """Keep the metrics and, per engine and per DMA queue, the busy intervals in microseconds (for timeline plots)."""
    t = json.load(open(os.path.join(d, "t.json")))
    s = json.load(open(os.path.join(d, "s.json")))
    key = [x for x in s if x.startswith("device_profile")]
    if len(key) != 1:
        sys.exit(f"[ERROR] {d}: expected one device_profile entry in s.json, found {key}")
    s = s[key[0]]
    t0 = min([i["timestamp"] for i in t["instruction"]] + [x["timestamp"] for x in t["dma"]])
    lanes, dma = {}, {}
    for i in t["instruction"]:
        if i["execution_unit"] == "compute":
            lane = f'{i["subgraph"]}:{"TensorMatrix" if i["label"] == "TensorMatrix" else i["subgroup"]}'
            lanes.setdefault(lane, []).append([round((i["timestamp"] - t0) / 1000, 3), round(i["duration"] / 1000, 3), i["opcode"]])
    for x in t["dma"]:
        dma.setdefault(f'{x["subgraph"]}:dma:{x["subgroup"]}', []).append([(x["timestamp"] - t0) / 1000, x["duration"] / 1000, x["transfer_size"]])
    merged = {}
    for lane, iv in dma.items():
        out = []
        for a, du, b in sorted(iv):
            if out and a <= out[-1][1] + 0.05:
                out[-1][1] = max(out[-1][1], a + du)
                out[-1][2] += b
            else:
                out.append([a, a + du, b])
        merged[lane] = [[round(a, 3), round(e - a, 3), b] for a, e, b in out]
    json.dump({"metrics": {m: s.get(m) for m in METRICS}, "lanes": lanes, "dma": merged}, open(os.path.join(d, "compact.json"), "w"))


# Hardware figures the checks compare against (Trainium2 and NeuronCore-v3 pages of the Neuron documentation).
HBM_PER_LOGICAL_CORE_GBPS = 2900 / 4  # 2.9 TB/s per chip, 4 logical cores per chip at LNC=2, if split evenly
TENSOR_E_HZ = 2.4e9                   # TensorE clock


def report(workdir: str, meta_path: str, out_path: str) -> None:
    meta = json.load(open(meta_path))
    res, counts_ok = {}, True
    for name, (_, _, expect) in CASES.items():
        ms = [json.load(open(f))["metrics"] for f in sorted(glob.glob(os.path.join(workdir, "run*", name, "compact.json")))]
        ts = [m["total_exec_time"] * 1e6 for m in ms if m.get("total_exec_time")]
        if not ts:
            continue
        r = {"n": len(ts), "us": round(statistics.median(ts), 2), "spread_us": round(max(ts) - min(ts), 2)}
        hbm = [m["hbm_read_bytes"] for m in ms if m.get("hbm_read_bytes")]
        if hbm:
            r["hbm_read_GBps"] = round(statistics.median(hbm) / (r["us"] * 1e3), 1)
        for metric, want in expect.items():
            got = sorted({m.get(metric) for m in ms})
            if got != [want]:
                r.setdefault("unexpected", {})[metric] = got
                counts_ok = False
        res[name] = r
    if "nop" in res:
        for r in res.values():
            r["net_us"] = round(r["us"] - res["nop"]["us"], 2)
    us = lambda n: res[n]["us"]
    checks = {"every_case_has_3_runs": all(res.get(n, {}).get("n") == 3 for n in CASES),
              "expected_instruction_and_byte_counts": counts_ok}

    def check(name, fn):
        try:
            checks[name] = bool(fn())
        except KeyError:
            checks[name] = False

    # Each check is one statement of the README. Comparisons need a 5 % margin, so that spread alone cannot pass them.
    check("dma_8KiB_blocks_reach_80pct_of_725GBps", lambda: res["dma_s8192_q2"]["hbm_read_GBps"] >= 0.80 * HBM_PER_LOGICAL_CORE_GBPS)
    check("dma_512B_blocks_4x_slower_than_8KiB_on_1_queue", lambda: us("dma_s512_q1") >= 4 * us("dma_s8192_q1"))
    check("dma_second_queue_helps_small_blocks", lambda: us("dma_s512_q2") <= 0.7 * us("dma_s512_q1"))
    # slope between 128 and 512 moving columns, so the fixed cost of the kernel cancels out
    check("matmul_one_moving_column_per_cycle_within_10pct",
          lambda: abs((us("mm_fp8_tb1_c512") - us("mm_fp8_tb1_c128")) / (512 * (512 - 128) / TENSOR_E_HZ * 1e6) - 1) <= 0.10)
    check("matmul_time_independent_of_tokens", lambda: 0.95 <= us("mm_fp8_tb128_c512") / us("mm_fp8_tb1_c512") <= 1.05)
    check("matmul_fp8_not_faster_than_bf16_at_these_shapes", lambda: us("mm_fp8_tb128_c512") >= 0.95 * us("mm_bf16_tb128_c512"))
    check("activation_cost_independent_of_function",
          lambda: max(us(f"act_{op}_sbuf") for op in ("relu", "silu", "gelu", "exp", "square")) <= 1.05 * min(us(f"act_{op}_sbuf") for op in ("relu", "silu", "gelu", "exp", "square")))
    check("vector_bf16_faster_than_fp32", lambda: us("vec_bf16") <= 0.7 * us("vec_fp32"))
    check("fused_psum_read_beats_hbm_round_trip", lambda: us("fuse_fused_tb128") <= 0.95 * us("fuse_hbm_tb128"))
    check("tensor_and_scalar_engines_overlap", lambda: us("par_both") <= 1.05 * max(us("par_mm"), us("par_act")))
    check("rgate_channels_on_partitions_faster_at_1_token", lambda: us("rgate_ch_fp32_tb1") <= 0.2 * us("rgate_tok_fp32_tb1"))
    check("expert_relu2_faster_than_swiglu_same_width", lambda: us("expert_relu2_i4096_tb128") <= 0.95 * us("expert_swiglu_i4096_tb128"))
    check("expert_tuned_faster_than_default", lambda: us("expert_relu2_i4096_tb128_tuned") <= 0.95 * us("expert_relu2_i4096_tb128"))
    result = {**meta, "results_us": res, "checks": checks}
    result["passed"] = meta.get("builds_ok") is True and meta.get("node", {}).get("instance_type", "").startswith("trn2.") \
        and all(v is True for v in checks.values())
    json.dump(result, open(out_path, "w"), indent=1)
    for k, v in checks.items():
        print(("[OK]    " if v else "[ERROR] ") + k)
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cases":
        print("\n".join(CASES))
    elif cmd == "build":
        build(sys.argv[2], sys.argv[3])
    elif cmd == "extract":
        extract(sys.argv[2])
    elif cmd == "report":
        report(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(f"unknown command {cmd}")
