"""Cases of the NKI workshop: build each kernel, run it on a NeuronCore, compare with NumPy, and time it.

  python3 workshop.py cases [chapter]          list the case names
  python3 workshop.py run <workdir> [name...]    build, check and time the cases (inside the image, with /dev/neuron*)
  python3 workshop.py build <workdir> [name...]  only compile the cases (no device needed)
  python3 workshop.py cores <workdir> <name> <iters> <set>...
                                                 run a built case on several logical cores at once, one host thread
                                                 per core; a set is "0", "0,1", "0-3" or "0-63:4" (first-last:step)

A case is (chapter, kernel, inputs, keyword arguments, NumPy reference, tolerance). Inputs are seeded random arrays.
The kernel is compiled to <workdir>/<name>/kernel.neff, loaded on one logical NeuronCore with nrtpy, executed once
with the inputs, compared with the reference, and then timed with the device clock. One JSON line per case.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "kernels"))

import numpy as np  # noqa: E402

RNG = np.random.default_rng(0)


def f32(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def bf16(*shape):
    import ml_dtypes
    return RNG.standard_normal(shape).astype(ml_dtypes.bfloat16)


def _np(x):
    return np.asarray(x, dtype=np.float32)


def _cases():
    import basics as b
    import combine as c
    import models as mo
    import shapes as sh
    import extras as ex
    import ml_dtypes
    relu = lambda x: np.maximum(x, 0)  # noqa: E731
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    cs = {}

    # grid=1 runs a case on one physical core. Under NEURON_LOGICAL_NC_CONFIG=2 a kernel launched without a grid
    # gets two programs, one per physical core of the logical core (grid=None asks for exactly that default launch).
    def add(name, chapter, fn, inputs, ref, tol=1e-6, grid=1, **kw):
        cs[name] = dict(chapter=chapter, fn=fn, inputs=inputs, kw=kw, ref=ref, tol=tol, grid=grid)

    add("copy_f512", "first-kernel", b.tile_copy, lambda: dict(a=f32(128, 512)), lambda a: a)
    add("add_f512", "first-kernel", b.add, lambda: dict(a=f32(128, 512), b=f32(128, 512)), lambda a, b: a + b)
    for blk in (512, 2048, 8192):
        for q in (1, 2):
            n = (32 << 20) // (128 * blk)
            add(f"stream_b{blk}_q{q}", "dma", b.stream, lambda n=n, blk=blk: dict(a=f32(n, 128 * blk // 4)),
                lambda a, blk=blk: a.reshape(a.shape[0], 128, blk // 4)[:, :, 0:1].sum(0), tol=1e-4, block_bytes=blk, queues=q)
    for parts in (4, 16, 32, 64, 128):  # same 16 MiB per case, only the number of partitions changes
        n = (16 << 20) // (parts * 2048 * 4)
        add(f"stream_p{parts}_c2048", "dma", b.stream_shape, lambda n=n, parts=parts: dict(a=f32(n, parts, 2048)),
            lambda a: a[:, :, 0:1].sum(0), tol=1e-4, parts=parts, cols=2048)
    for strided in (False, True):
        n = (16 << 20) // (128 * 512 * 4)
        add(f"stream_p128_c512_{'strided' if strided else 'contiguous'}", "dma", b.stream_shape,
            (lambda n=n: dict(a=f32(128, n * 512))) if strided else (lambda n=n: dict(a=f32(n, 128, 512))),
            (lambda a: a.reshape(128, -1, 512)[:, :, 0].sum(1)[:, None]) if strided else (lambda a: a[:, :, 0:1].sum(0)),
            tol=1e-4, parts=128, cols=512, strided=strided)
    for k, m, n in ((128, 128, 512), (1024, 128, 512), (1024, 1, 512)):
        add(f"matmul_k{k}_m{m}_n{n}", "tensore", b.matmul, lambda k=k, m=m, n=n: dict(at=bf16(k, m), b=bf16(k, n)),
            lambda at, b: _np(at).T @ _np(b), tol=2e-2)
    for op, ref in (("relu", relu), ("silu", lambda x: x * sig(x)), ("exp", np.exp), ("square", np.square)):
        add(f"act_{op}", "scalar-vector", b.activation, lambda: dict(a=f32(128, 2048)), lambda a, ref=ref: ref(a), tol=1e-2, op=op)
    for mode in ("fused", "hbm"):
        add(f"mm_relu_{mode}", "fusion", c.mm_relu, lambda: dict(xt=bf16(8192, 128), w=bf16(8192, 512), scratch=np.zeros((128, 512), np.float32)),
            lambda xt, w, scratch: relu(_np(xt).T @ _np(w)), tol=5e-2, mode=mode)
    for T in (1, 128):
        for mode in ("fused", "hbm"):
            def ref(x, g, w, scratch):
                y = x / np.sqrt((x.astype(np.float64) ** 2).mean(1, keepdims=True) + 1e-6) * g
                return y.astype(ml_dtypes.bfloat16).astype(np.float32) @ _np(w)
            add(f"rmsnorm_qkv_{mode}_t{T}", "fusion", c.rmsnorm_qkv,
                lambda T=T: dict(x=f32(T, 4096), g=f32(T, 4096), w=(0.02 * f32(4096, 384)).astype(ml_dtypes.bfloat16),
                                 scratch=np.zeros((T, 4096), ml_dtypes.bfloat16)), ref, tol=3e-2, mode=mode)
    for mode in ("mm", "act", "both"):
        def ref(st, mv, a, mode=mode):
            top = 256 * (_np(st).T @ _np(mv)) if mode != "act" else np.zeros((1, 512), np.float32)
            return np.concatenate([top, relu(a) if mode != "mm" else np.zeros_like(a)])
        add(f"two_engines_{mode}", "two-engines", c.two_engines, lambda: dict(st=bf16(128, 1), mv=bf16(128, 512), a=f32(128, 512)),
            ref, tol=5e-2, mode=mode)
    # tiling, layout, pipelining, low precision, several cores
    for mkn in ((128, 512, 1024), (1024, 1024, 1024), (2048, 2048, 2048)):
        M, N, K = mkn
        add(f"matmul_tiled_{M}x{N}x{K}", "tiling", sh.matmul_tiled, lambda M=M, N=N, K=K: dict(at=bf16(K, M), b=bf16(K, N)),
            lambda at, b: _np(at).T @ _np(b), tol=2e-2)
    for g in (1, 2, None):
        add(f"matmul_tiled_2048x2048x2048_grid{g or 'default'}", "cores", sh.matmul_tiled, lambda: dict(at=bf16(2048, 2048), b=bf16(2048, 2048)),
            lambda at, b: _np(at).T @ _np(b), tol=2e-2, grid=g)
    n1g = (256 << 20) // (128 * 8192)
    for g, G in ((1, 1), (2, 2), (None, 2)):
        add(f"stream_256m_grid{g or 'default'}", "cores", b.stream_split, lambda: dict(a=f32(n1g, 128 * 2048)),
            lambda a, G=G: np.stack([a.reshape(n1g, 128, 2048)[p::G, :, 0].sum(0) for p in range(G)], 1), tol=1e-4, grid=g)
    add("transpose_128x4096", "layout", sh.transpose, lambda: dict(x=bf16(128, 4096)), lambda x: _np(x).T, tol=1e-6)
    for shape in ((1, 8192), (128, 64), (128, 8192)):
        add(f"gate_{shape[0]}x{shape[1]}", "layout", sh.elementwise_gate, lambda shape=shape: dict(x=f32(*shape), h=f32(*shape), a=f32(*shape), b=f32(*shape)),
            lambda x, h, a, b: a * x + b * h, tol=1e-5)
    for depth in (1, 2, 4):
        add(f"stream_exp_depth{depth}", "pipelining", sh.stream_exp, lambda: dict(a=(0.1 * f32(64, 128, 2048))),
            lambda a: np.exp(a.astype(np.float64)).sum(axis=(0, 2))[:, None], tol=1e-3, depth=depth)
    for dt in ("bf16", "fp8"):
        def mk(dt=dt):
            at, b_ = f32(1024, 128), f32(1024, 512)
            t = ml_dtypes.bfloat16 if dt == "bf16" else ml_dtypes.float8_e4m3
            return dict(at=at.astype(t), b=b_.astype(t))
        add(f"matmul_{dt}_k1024", "low-precision", b.matmul, mk, lambda at, b: _np(at).T @ _np(b), tol=2e-2)
    for dt, dbl in (("bf16", False), ("fp8", False), ("fp8", True)):
        def mk(dt=dt):  # small integers are exact in bf16 and in fp8 e4m3, so the check is exact too
            t = ml_dtypes.bfloat16 if dt == "bf16" else ml_dtypes.float8_e4m3
            return dict(st=RNG.integers(-2, 3, (128, 128)).astype(np.float32).astype(t), mv=RNG.integers(-2, 3, (128, 512)).astype(np.float32).astype(t))
        def mk2(mk=mk, dbl=dbl):
            d_ = mk()
            if dbl:  # [128, 2, *]: the contraction is split over the partitions and the first free dimension
                t = d_["st"].dtype
                d_ = dict(st=RNG.integers(-2, 3, (128, 2, 128)).astype(np.float32).astype(t), mv=RNG.integers(-2, 3, (128, 2, 512)).astype(np.float32).astype(t))
            return d_
        add(f"matmul_rate_{dt}{'_double' if dbl else ''}", "low-precision", sh.matmul_rate, mk2,
            lambda st, mv: 1024 * np.einsum("pkm,pkn->mn", _np(st).reshape(128, -1, st.shape[-1]), _np(mv).reshape(128, -1, mv.shape[-1])),
            tol=1e-6, double_fp8=dbl)
    # the same kernel without a grid: both physical cores of the logical core run it, for the multi-core probe
    add("matmul_rate_bf16_griddefault", "cores", sh.matmul_rate, lambda: dict(st=bf16(128, 128), mv=bf16(128, 512)),
        lambda st, mv: 1024 * (_np(st).T @ _np(mv)), tol=1e-2, grid=None)
    # long executions for `workshop.py cores`: a few milliseconds each, so that 64 host threads launching them
    # one after the other do not decide the time
    for g in (1, None):
        add(f"matmul_rate_bf16_long_grid{g or 'default'}", "cores", sh.matmul_rate, lambda: dict(st=bf16(128, 128), mv=bf16(128, 512)),
            lambda st, mv: 16384 * (_np(st).T @ _np(mv)), tol=1e-2, grid=g, reps=16384)
        add(f"stream_1g_grid{g or 'default'}", "cores", b.stream_split, lambda: dict(a=f32(1024, 128 * 2048)),
            lambda a, G=g or 2: np.stack([a.reshape(1024, 128, 2048)[p::G, :, 0].sum(0) for p in range(G)], 1), tol=1e-4, grid=g)
    # whole layers
    for T in (1, 128):
        add(f"expert_relu2_t{T}", "expert", mo.expert, lambda T=T: dict(xt=bf16(4096, T), w_up=(0.03 * f32(4096, 2048)).astype(ml_dtypes.bfloat16),
            w_down=(0.03 * f32(2048, 4096)).astype(ml_dtypes.bfloat16)),
            lambda xt, w_up, w_down: (np.maximum(_np(xt).T @ _np(w_up), 0) ** 2).astype(ml_dtypes.bfloat16).astype(np.float32) @ _np(w_down), tol=3e-2, act="relu2")
        add(f"expert_swiglu_t{T}", "expert", mo.expert, lambda T=T: dict(xt=bf16(4096, T), w_up=(0.03 * f32(4096, 2048)).astype(ml_dtypes.bfloat16),
            w_down=(0.03 * f32(2048, 4096)).astype(ml_dtypes.bfloat16), w_gate=(0.03 * f32(4096, 2048)).astype(ml_dtypes.bfloat16)),
            lambda xt, w_up, w_down, w_gate: (((lambda g: g * sig(g))(_np(xt).T @ _np(w_gate))) * (_np(xt).T @ _np(w_up))).astype(ml_dtypes.bfloat16).astype(np.float32) @ _np(w_down),
            tol=3e-2, act="swiglu")
    add("gather_rows_4096x1024", "sparse-rows", mo.gather_rows,
        lambda: dict(table=bf16(4096, 1024), idx=RNG.choice(4096, 128, replace=False).astype(np.int32).reshape(128, 1)),
        lambda table, idx: _np(table)[idx[:, 0]], tol=1e-6)
    for T in (1, 128):
        add(f"rmsnorm_t{T}", "rmsnorm", mo.rmsnorm, lambda T=T: dict(x=f32(T, 8192), g=f32(T, 8192)),
            lambda x, g: x / np.sqrt((x.astype(np.float64) ** 2).mean(1, keepdims=True) + 1e-6) * g, tol=1e-2)
    for S in (512, 2048):
        def ref(qt, kt, v):
            q, k, vv = _np(qt).T, _np(kt).T, _np(v)
            sc = q @ k.T / np.sqrt(q.shape[1]); sc = np.exp(sc - sc.max(1, keepdims=True))
            return (sc / sc.sum(1, keepdims=True)) @ vv
        add(f"attention_s{S}", "attention", mo.attention, lambda S=S: dict(qt=bf16(128, S), kt=bf16(128, S), v=bf16(S, 128)), ref, tol=3e-2)
    # follow-up cases (kernels/extras.py), one question each
    for cols in (256, 64):  # 1 KiB and 256 B runs per partition, against the 2 KiB of stream_p128_c512_*
        for strided in (False, True):
            n = (16 << 20) // (128 * cols * 4)
            mk = (lambda n=n, cols=cols: dict(a=f32(128, n * cols))) if strided else (lambda n=n, cols=cols: dict(a=f32(n, 128, cols)))
            ref = (lambda a, cols=cols: a.reshape(128, -1, cols)[:, :, 0].sum(1, keepdims=True)) if strided else (lambda a: a[:, :, 0:1].sum(0))
            add(f"stream_p128_c{cols}_{'strided' if strided else 'contiguous'}", "dma", b.stream_shape, mk, ref, tol=1e-4,
                parts=128, cols=cols, strided=strided)
    for blk in (1024, 4096, 16384):  # bytes per partition per DMA: 128 KiB, 512 KiB and 2 MiB per instruction
        n = (32 << 20) // (128 * blk)
        add(f"stream_b{blk}_q2", "dma", b.stream, lambda n=n, blk=blk: dict(a=f32(n, 128 * blk // 4)),
            lambda a, blk=blk: a.reshape(a.shape[0], 128, blk // 4)[:, :, 0:1].sum(0), tol=1e-4, block_bytes=blk, queues=2)
    acts = dict(relu=relu, exp=np.exp)
    for ops in (("relu",), ("exp",), ("relu", "exp")):
        add(f"act_seq_{'_'.join(ops)}", "scalar-vector", ex.act_sequence, lambda: dict(a=f32(128, 512)),
            lambda a, ops=ops: acts[ops[255 % len(ops)]](a), tol=1e-3, ops=ops)
    for mode in ("fused", "hbm"):
        add(f"two_step_{mode}", "fusion", ex.two_step, lambda: dict(a=f32(64, 128, 1024), scratch=np.zeros((64, 128, 1024), np.float32)),
            lambda a, scratch: 2 * a + 1, tol=1e-6, mode=mode)
    for dt, mk in (("fp32", f32), ("bf16", bf16), ("fp8", lambda *s: f32(*s).astype(ml_dtypes.float8_e4m3))):
        add(f"stream_dtype_{dt}", "low-precision", ex.stream_dtype, lambda mk=mk: dict(a=mk(64, 128, 1024)),
            lambda a: _np(a)[:, :, 0:1].sum(0), tol=1e-3)
    add("matmul_resident_2048x2048x2048", "tiling", ex.matmul_resident, lambda: dict(at=bf16(2048, 2048), b=bf16(2048, 2048)),
        lambda at, b: _np(at).T @ _np(b), tol=2e-2)
    for st in ("token", "weight"):
        ref = (lambda xt, w: _np(xt).T @ _np(w)) if st == "token" else (lambda xt, w: (_np(xt).T @ _np(w)).reshape(-1, 128).T)
        add(f"matvec_{st}_stationary", "layout", ex.matvec, lambda: dict(xt=bf16(1024, 1), w=bf16(1024, 4096)), ref, tol=2e-2, stationary=st)
    for live in (2, 4, 8):  # live 128-row blocks out of 16 of a [2048, 4096] bf16 weight, every other block
        idx = lambda live=live: (np.arange(128)[:, None] + 256 * np.arange(live)[None, :]).astype(np.int32)
        for mode in ("contiguous", "indirect"):
            add(f"live_blocks_{live}_{mode}", "sparse-rows", ex.live_blocks, lambda idx=idx: dict(w=bf16(2048, 4096), idx=idx()),
                lambda w, idx: _np(w)[idx, 0].sum(1, keepdims=True), tol=1e-2, mode=mode)
    for M in (1, 4, 16):  # rows of 512 fp32 per partition per instruction
        add(f"gather_rows_batched_m{M}", "sparse-rows", ex.gather_rows_batched,
            lambda M=M: dict(table=f32(8192, 512), idx=RNG.integers(0, 8192, (128, M)).astype(np.int32)),
            lambda table, idx: table[idx.T.reshape(-1)].reshape(128, -1), tol=1e-6)
    for reps in (4096, 8192, 9472, 9536, 12288, 16384):  # the same matmul unrolled into longer and longer instruction streams
        add(f"matmul_rate_bf16_r{reps}", "pipelining", sh.matmul_rate, lambda: dict(st=bf16(128, 128), mv=bf16(128, 512)),
            lambda st, mv, reps=reps: reps * (_np(st).T @ _np(mv)), tol=1e-2, reps=reps)
    for F in (512, 2048, 8192):
        def nzc_in(F=F):
            x = f32(128, F)
            x[RNG.random((128, F)) < 0.75] = 0
            return dict(x=x)
        add(f"count_nonzero_f{F}", "sparse-rows", ex.count_nonzero, nzc_in,
            lambda x: np.where(np.arange(128)[:, None] % 16 == 0, (x != 0).sum(1, keepdims=True), -1).astype(np.float32), tol=1e-6)
    return cs


def close(got, want, tol):
    want = _np(want)
    got = _np(got).reshape(want.shape)
    err = float(np.max(np.abs(got - want)) / (np.max(np.abs(want)) + 1e-30))
    return err <= tol, err


def run(workdir, names, build_only=False, cases=None):
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    import nki
    from nki.framework.compiled import StandaloneKernel
    if not build_only:
        from nrtpy.nrtpy_model import NrtpyModel
        from nrtpy.nrtpy_tensor import NrtpyTensor
    cs = cases or _cases()
    for name in names:
        case = cs[name]
        d = os.path.join(workdir, name)
        os.makedirs(d, exist_ok=True)
        inputs = case["inputs"]()
        rec = {"case": name, "chapter": case["chapter"]}
        try:
            k = nki.jit(case["fn"])._to_subclass(StandaloneKernel, target="trn2", artifacts_dir=d)
            if case["grid"] is not None:
                k = k[case["grid"]]
            cwd = os.getcwd(); os.chdir(d)
            try:
                k(**inputs, **case["kw"])
            except ImportError:
                pass
            os.chdir(cwd)
            if not os.path.exists(os.path.join(d, "kernel.neff")):
                raise RuntimeError("the compiler wrote no kernel.neff")
            if build_only:
                rec.update(built=True); print(json.dumps(rec), flush=True); continue
            m = NrtpyModel.load_from_neff(os.path.join(d, "kernel.neff"))
            ins = {n: NrtpyTensor.from_numpy(np.ascontiguousarray(inputs[n])) for n in m.input_tensors_info}
            outs = {n: NrtpyTensor.from_numpy(_zeros(v)) for n, v in m.output_tensors_info.items()}
            m(ins, outs)
            got = next(iter(outs.values())).numpy()
            ok, err = close(got, case["ref"](**inputs), case["tol"])
            b = m.benchmark(ins, outs, warmup_iter=5, benchmark_iter=20, mode="device")
            rec.update(correct=ok, max_rel_err=err, device_us_mean=b.mean_ms * 1e3, device_us_min=b.min_ms * 1e3, iterations=b.iterations)
        except Exception as e:  # one broken case must not hide the others
            rec.update(correct=False, error=f"{type(e).__name__}: {str(e)[:300]}")
        print(json.dumps(rec), flush=True)


def _zeros(info):
    """Zeros for a NEFF tensor; nrtpy names bf16/fp8 as strings that NumPy only knows through ml_dtypes."""
    import ml_dtypes
    dt = info.dtype
    if isinstance(dt, str) and hasattr(ml_dtypes, dt):
        dt = getattr(ml_dtypes, dt)
    return np.zeros(info.shape, dtype=dt)


def _core_set(text):
    if "-" not in text:
        return [int(c) for c in text.split(",")]
    first, rest = text.split("-")
    last, step = (rest.split(":") + ["1"])[:2]
    return list(range(int(first), int(last) + 1, int(step)))


def cores(workdir, name, iters, sets):
    """Load the NEFF of one built case on every core of a set and start them together behind a barrier.

    Each thread times its own `iters` executions with the host clock, so per_core_ms includes the launch cost of
    every execution; it is the number to compare between sets, not an absolute kernel time.
    """
    import threading
    import time
    import nrtpy
    from nrtpy.nrtpy_model import NrtpyModel
    from nrtpy.nrtpy_tensor import NrtpyTensor
    nrtpy.configure(visible_cores=list(range(64)), logical_nc_config=2)
    neff = os.path.join(workdir, name, "kernel.neff")
    for text in sets:
        cs = _core_set(text)
        ms = [NrtpyModel.load_from_neff(neff, core_id=c) for c in cs]
        io = [({k: NrtpyTensor.from_numpy(_zeros(v), core_id=c) for k, v in m.input_tensors_info.items()},
               {k: NrtpyTensor.from_numpy(_zeros(v), core_id=c) for k, v in m.output_tensors_info.items()})
              for m, c in zip(ms, cs)]
        for m, (i, o) in zip(ms, io):
            for _ in range(3):
                m(i, o)
        bar, res = threading.Barrier(len(ms)), [0.0] * len(ms)

        def one(j):
            bar.wait()
            t = time.perf_counter()
            for _ in range(iters):
                ms[j](*io[j])
            res[j] = (time.perf_counter() - t) / iters * 1e3
        th = [threading.Thread(target=one, args=(j,)) for j in range(len(ms))]
        [t.start() for t in th]
        [t.join() for t in th]
        print(json.dumps({"case": name, "cores": cs, "iters": iters, "per_core_ms": [round(x, 4) for x in res],
                          "max_ms": round(max(res), 4)}), flush=True)
        del ms, io


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cases":
        ch = sys.argv[2] if len(sys.argv) > 2 else None
        print("\n".join(n for n, c in _cases().items() if ch in (None, c["chapter"])))
    elif cmd in ("run", "build"):
        run(sys.argv[2], sys.argv[3:] or list(_cases()), build_only=cmd == "build")
    elif cmd == "cores":
        cores(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:])
