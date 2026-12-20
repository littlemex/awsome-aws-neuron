"""Chapters on combining operations: fusing two operations, and running two engines at the same time."""
import nki.isa as nisa
import nki.language as nl

P = 128


def _load_stationary(xt):
    """xt[K, T] (K a multiple of 128) -> SBUF tile [128, K / 128, T]."""
    K, T = xt.shape
    s = nl.ndarray((P, K // P, T), dtype=xt.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=s[:, k, :], src=xt[k * P:(k + 1) * P, :])
    return s


def mm_relu(xt, w, scratch, mode="fused"):
    """h[T, N] = relu(xt[K, T].T @ w[K, N]) with N <= 512.

    mode="fused": ScalarE reads the matmul result straight from PSUM.
    mode="hbm":   the result is copied PSUM -> SBUF -> HBM (scratch[T, N]) and read back before relu, as two
                  separate kernels would do.
    """
    K, T = xt.shape
    N = w.shape[1]
    s = _load_stationary(xt)
    ps = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.psum)
    for k in range(K // P):
        m = nl.ndarray((P, N), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, :])
        nisa.nc_matmul(dst=ps, stationary=s[:, k, :], moving=m, accumulate=k > 0)
    h = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
    if mode == "fused":
        nisa.activation(dst=h, op=nl.relu, data=ps)
    else:
        z = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=z, src=ps, engine=nisa.engine.vector)
        nisa.dma_copy(dst=scratch, src=z)
        z2 = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=z2, src=scratch)
        nisa.activation(dst=h, op=nl.relu, data=z2)
    out = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=h)
    return out


def two_engines(st, mv, a, reps=256, mode="both"):
    """Independent work for TensorE and ScalarE in one kernel, with no data dependency between them.

    TensorE: reps matmuls of st[128, 1] and mv[128, 512] summed in PSUM (= reps * st.T @ mv).
    ScalarE: reps relu passes over a[128, 512] (every pass writes the same relu(a)).
    mode="mm" | "act" | "both". Returns [mm result (1, 512); relu result (128, 512)] stacked as [129, 512].
    """
    s = nl.ndarray(st.shape, dtype=st.dtype, buffer=nl.sbuf)
    m = nl.ndarray(mv.shape, dtype=mv.dtype, buffer=nl.sbuf)
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=s, src=st)
    nisa.dma_copy(dst=m, src=mv)
    nisa.dma_copy(dst=x, src=a)
    ps = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.psum)
    y = nl.ndarray((P, 2, 512), dtype=nl.float32, buffer=nl.sbuf)
    r = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=r, value=0.0)
    nisa.memset(dst=y, value=0.0)
    for i in range(reps):
        if mode in ("mm", "both"):
            nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=i > 0)
        if mode in ("act", "both"):
            nisa.activation(dst=y[:, i % 2, :], op=nl.relu, data=x)
    if mode in ("mm", "both"):
        nisa.tensor_copy(dst=r, src=ps, engine=nisa.engine.vector)
    out = nl.ndarray((P + 1, 512), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out[0:1, :], src=r)
    nisa.dma_copy(dst=out[1:P + 1, :], src=y[:, (reps - 1) % 2, :])
    return out


def rmsnorm_qkv(x, g, w, scratch, mode="fused"):
    """out[T, N] = rmsnorm(x[T, H]) * g @ w[H, N] (N <= 512, T <= 128), the input projection of attention.

    mode="fused": the normalised rows stay in SBUF, TensorE transposes them and multiplies.
    mode="hbm":   the normalised rows go to HBM (scratch[T, H]) and are read back, as two kernels would do.
    """
    T, H = x.shape
    N = w.shape[1]
    xs = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    gs = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=x)
    nisa.dma_copy(dst=gs, src=g)
    sq = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    ss = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=xs, reduce_op=nl.add, reduce_res=ss)
    rr = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=rr, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=1e-6)
    y = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=y, data=xs, op0=nl.multiply, operand0=rr, op1=nl.multiply, operand1=gs)
    if mode == "hbm":
        nisa.dma_copy(dst=scratch, src=y)
        y = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=y, src=scratch)
    yT = nl.ndarray((P, H // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(H // P):
        pt = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=y[:, j * P:(j + 1) * P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=yT[:, j, :], src=pt, engine=nisa.engine.vector)
    ps = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.psum)
    for k in range(H // P):
        m = nl.ndarray((P, N), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, :])
        nisa.nc_matmul(dst=ps, stationary=yT[:, k, :], moving=m, accumulate=k > 0)
    o = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o, src=ps, engine=nisa.engine.vector)
    out = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=o)
    return out
