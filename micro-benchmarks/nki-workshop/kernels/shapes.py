"""Chapters on tiling, layout, software pipelining, low precision and several cores."""
import nki.isa as nisa
import nki.language as nl

P = 128


def matmul_tiled(at, b):
    """c[M, N] = at[K, M].T @ b[K, N] for any M, N, K that are multiples of 128, 512 and 128.

    The output is cut into [128, 512] tiles: 128 rows is the most one stationary tile can give TensorE, 512 fp32
    columns fill one PSUM bank. With a grid of G programs, program p takes every G-th column tile.
    """
    K, M = at.shape
    N = b.shape[1]
    G = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    for mi in range(M // P):
        s = nl.ndarray((P, K // P, P), dtype=at.dtype, buffer=nl.sbuf)
        for k in range(K // P):
            nisa.dma_copy(dst=s[:, k, :], src=at[k * P:(k + 1) * P, mi * P:(mi + 1) * P])
        for ni in range(p, N // 512, G):
            ps = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            for k in range(K // P):
                m = nl.ndarray((P, 512), dtype=b.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=m, src=b[k * P:(k + 1) * P, ni * 512:(ni + 1) * 512])
                nisa.nc_matmul(dst=ps, stationary=s[:, k, :], moving=m, accumulate=k > 0)
            c = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=c, src=ps, engine=nisa.engine.vector)
            nisa.dma_copy(dst=out[mi * P:(mi + 1) * P, ni * 512:(ni + 1) * 512], src=c)
    return out


def transpose(x):
    """out[F, T] = x[T, F].T for T <= 128 and F a multiple of 128, through TensorE (nc_transpose) and PSUM."""
    T, F = x.shape
    xs = nl.ndarray((T, F), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=x)
    out = nl.ndarray((F, T), dtype=x.dtype, buffer=nl.shared_hbm)
    for j in range(F // P):
        pt = nl.ndarray((P, T), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=xs[:, j * P:(j + 1) * P], engine=nisa.engine.tensor)
        t = nl.ndarray((P, T), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=t, src=pt, engine=nisa.engine.vector)
        nisa.dma_copy(dst=out[j * P:(j + 1) * P, :], src=t)
    return out


def elementwise_gate(x, h, a, b):
    """out = a * x + b * h, element by element, for any 2D shape with at most 128 rows.

    The same arithmetic is fast or slow depending on the layout the caller picks: [1, 8192] keeps one of the 128
    partitions busy, [128, 64] keeps all of them busy.
    """
    R, F = x.shape
    t = {}
    for n, v in (("x", x), ("h", h), ("a", a), ("b", b)):
        t[n] = nl.ndarray((R, F), dtype=v.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t[n], src=v)
    ax = nl.ndarray((R, F), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ax, data1=t["a"], data2=t["x"], op=nl.multiply, engine=nisa.engine.vector)
    bh = nl.ndarray((R, F), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=bh, data1=t["b"], data2=t["h"], op=nl.multiply, engine=nisa.engine.vector)
    y = nl.ndarray((R, F), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=y, data1=ax, data2=bh, op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((R, F), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y)
    return out


def stream_exp(a, depth=2):
    """For every block a[i] ([128, F] fp32): load it, then ScalarE computes exp and adds the row sums into acc.

    depth is the number of SBUF slots the loads rotate through. With depth=1 the load of block i+1 must wait until
    ScalarE has finished block i; with depth>=2 the load runs while ScalarE works on the previous block.
    Returns acc[128, 1] = sum over blocks of the row sums of exp(a[i]).
    """
    n, _, F = a.shape
    ring = nl.ndarray((P, depth, F), dtype=nl.float32, buffer=nl.sbuf)
    e = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf)
    rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for i in range(n):
        nisa.dma_copy(dst=ring[:, i % depth, :], src=a[i])
        nisa.activation_reduce(dst=e, op=nl.exp, data=ring[:, i % depth, :], reduce_op=nl.add, reduce_res=rs)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=rs, op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=acc)
    return out


def matmul_rate(st, mv, reps=1024, double_fp8=False):
    """reps matmuls of SBUF-resident st[128, 128] and mv[128, 512], summed in one PSUM bank (= reps * st.T @ mv).

    The operands are loaded once, so the time is TensorE alone: the cost of one matmul for this data type.
    double_fp8=True asks TensorE for the FP8 double-row mode of NeuronCore-v3: st[128, 2, M] and mv[128, 2, N],
    so one instruction contracts 2 x 128 = 256 elements (two FP8 products per cell per cycle).
    """
    s = nl.ndarray(st.shape, dtype=st.dtype, buffer=nl.sbuf)
    m = nl.ndarray(mv.shape, dtype=mv.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=s, src=st)
    nisa.dma_copy(dst=m, src=mv)
    ps = nl.ndarray((st.shape[-1], mv.shape[-1]), dtype=nl.float32, buffer=nl.psum)
    mode = nisa.matmul_perf_mode.double_row if double_fp8 else nisa.matmul_perf_mode.none
    for i in range(reps):
        nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=i > 0, perf_mode=mode)
    c = nl.ndarray(ps.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c, src=ps, engine=nisa.engine.vector)
    out = nl.ndarray(ps.shape, dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=c)
    return out
