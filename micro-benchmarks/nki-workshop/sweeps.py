"""Parameter sweeps around the workshop cases: the same kernels, many more shapes, one JSON line per point.

  python3 sweeps.py cases [group]          list the sweep points
  python3 sweeps.py run <workdir> [name...]  build, check and time them (inside the image, with /dev/neuron*)

Groups:
  mm_shape     matmul_rate with stationary [128, M] and moving [128, N], BF16, 4096 matmuls: how the time of one
               matmul depends on M and N.
  mm_fp8       the same for FP8 e4m3, with and without the double_row mode.
  act_rate     act_sequence (relu) unrolled 4096 to 12288 times: whether ScalarE has a boundary in the number of
               instructions like the one matmul_rate shows on TensorE.
  stream_grid  stream over 32 MiB, every DMA size per partition from 256 B to 16 KiB, with one and two trigger queues.
  exp_depth    stream_exp over 64 MiB for block widths 512, 2048 and 8192 and 1 to 8 SBUF slots.
The points are built and timed exactly like workshop.py cases (same reference check, same device clock).
"""
import sys

import numpy as np

import workshop as w


def sweep_cases():
    import basics as b
    import extras as ex
    import shapes as sh
    import ml_dtypes
    cs = {}

    def add(name, group, fn, inputs, ref, tol=1e-6, grid=1, **kw):
        cs[name] = dict(chapter=group, fn=fn, inputs=inputs, kw=kw, ref=ref, tol=tol, grid=grid)

    def ints(shape, t):  # small integers are exact in bf16 and in fp8 e4m3, so the sums are exact too
        return w.RNG.integers(-2, 3, shape).astype(np.float32).astype(t)

    def rate_ref(reps):
        return lambda st, mv: reps * np.einsum("pkm,pkn->mn", w._np(st).reshape(128, -1, st.shape[-1]),
                                               w._np(mv).reshape(128, -1, mv.shape[-1]))

    reps = 4096
    for M in (1, 32, 64, 128):
        for N in (32, 64, 96, 128, 256, 512):
            add(f"mm_shape_m{M}_n{N}", "mm_shape", sh.matmul_rate,
                lambda M=M, N=N: dict(st=ints((128, M), ml_dtypes.bfloat16), mv=ints((128, N), ml_dtypes.bfloat16)),
                rate_ref(reps), reps=reps)
    for dbl in (False, True):
        for N in (64, 128, 256, 512):
            k = (128, 2) if dbl else (128,)
            add(f"mm_fp8{'_double' if dbl else ''}_n{N}", "mm_fp8", sh.matmul_rate,
                lambda N=N, k=k: dict(st=ints(k + (128,), ml_dtypes.float8_e4m3), mv=ints(k + (N,), ml_dtypes.float8_e4m3)),
                rate_ref(reps), reps=reps, double_fp8=dbl)
    for r in (4096, 8192, 9472, 9536, 12288):
        add(f"act_rate_r{r}", "act_rate", ex.act_sequence, lambda: dict(a=w.f32(128, 512)),
            lambda a: np.maximum(a, 0), tol=1e-6, ops=("relu",), reps=r)
    for blk in (256, 512, 1024, 2048, 4096, 8192, 16384):  # stream keeps 8 slots, so 16 KiB is the largest that fits
        for q in (1, 2):
            n = (32 << 20) // (128 * blk)
            add(f"stream_grid_b{blk}_q{q}", "stream_grid", b.stream, lambda n=n, blk=blk: dict(a=w.f32(n, 128 * blk // 4)),
                lambda a, blk=blk: a.reshape(a.shape[0], 128, blk // 4)[:, :, 0:1].sum(0), tol=1e-4,
                block_bytes=blk, queues=q)
    for F in (512, 2048, 8192):
        n = (64 << 20) // (128 * F * 4)
        for depth in (1, 2, 3, 4, 6, 8):
            if (depth + 1) * F * 4 > 160 * 1024:  # the slots and the exp buffer must fit in one SBUF partition
                continue
            add(f"exp_depth_f{F}_d{depth}", "exp_depth", sh.stream_exp, lambda n=n, F=F: dict(a=0.1 * w.f32(n, 128, F)),
                lambda a: np.exp(a.astype(np.float64)).sum(axis=(0, 2))[:, None], tol=1e-3, depth=depth)
    return cs


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cases":
        g = sys.argv[2] if len(sys.argv) > 2 else None
        print("\n".join(n for n, c in sweep_cases().items() if g in (None, c["chapter"])))
    elif cmd == "run":
        cs = sweep_cases()
        w.run(sys.argv[2], sys.argv[3:] or list(cs), cases=cs)
