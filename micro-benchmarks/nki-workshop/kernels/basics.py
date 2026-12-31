"""Chapters on the first kernel, DMA, TensorE, ScalarE and VectorE.

Every kernel here is small on purpose: one idea per kernel, inputs and outputs in HBM, and a NumPy reference in
workshop.py that the result is compared with on the device.
"""
import nki.isa as nisa
import nki.language as nl

P = 128  # partitions of SBUF and PSUM, and rows of the TensorE array


def tile_copy(a):
    """HBM -> SBUF -> HBM for one tile a[128, F]: the smallest complete kernel."""
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)  # the result lives in HBM
    t = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)          # a tile in on-chip SBUF
    nisa.dma_copy(dst=t, src=a)                                     # HBM -> SBUF
    nisa.dma_copy(dst=out, src=t)                                   # SBUF -> HBM
    return out


def add(a, b):
    """out = a + b for a[128, F], b[128, F] on VectorE."""
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray(b.shape, dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    nisa.dma_copy(dst=y, src=b)
    z = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=y, op=nl.add, engine=nisa.engine.vector)
    nisa.dma_copy(dst=out, src=z)
    return out


def stream(a, block_bytes=8192, queues=2):
    """Read all of a[N, 128 * block_bytes / 4] (fp32) from HBM in blocks of block_bytes per partition.

    Block i is a[i] viewed as [128, block_bytes / 4]. The DMAs alternate between `queues` trigger queues and land in a
    ring of 8 SBUF slots. VectorE adds column 0 of every block into acc[128, 1], so every block must really arrive;
    the result is that sum, which workshop.py checks.
    """
    n, F = a.shape[0], block_bytes // 4
    qs = (nisa.engine.sync, nisa.engine.scalar)[:queues]
    ring = nl.ndarray((P, 8, F), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for i in range(n):
        nisa.dma_copy(dst=ring[:, i % 8, :], src=a[i].reshape((P, F)),
                      dge_mode=nisa.dge_mode.hwdge, engine=qs[i % len(qs)])
        nisa.tensor_tensor(dst=acc, data1=acc, data2=ring[:, i % 8, 0:1], op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=acc)
    return out


def stream_split(a, block_bytes=8192):
    """stream() split over the programs of a grid: program p of G reads blocks p, p + G, p + 2G, ...

    out[:, p] is program p's sum of column 0 of its blocks, so every program must really read its share.
    """
    G = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    n, F = a.shape[0], block_bytes // 4
    qs = (nisa.engine.sync, nisa.engine.scalar)
    ring = nl.ndarray((P, 8, F), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for j, i in enumerate(range(p, n, G)):
        nisa.dma_copy(dst=ring[:, j % 8, :], src=a[i].reshape((P, F)),
                      dge_mode=nisa.dge_mode.hwdge, engine=qs[j % 2])
        nisa.tensor_tensor(dst=acc, data1=acc, data2=ring[:, j % 8, 0:1], op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out[:, p:p + 1], src=acc)
    return out


def matmul(at, b):
    """c[M, N] = at[K, M].T @ b[K, N] with K a multiple of 128, M <= 128, N <= 512, bf16 in, fp32 out.

    TensorE multiplies a stationary [128, M] tile with a moving [128, N] tile and writes [M, N] into PSUM.
    The K / 128 partial products are summed in the same PSUM tile (accumulate=True after the first one).
    """
    K, M = at.shape
    N = b.shape[1]
    ps = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.psum)
    for k in range(K // P):
        s = nl.ndarray((P, M), dtype=at.dtype, buffer=nl.sbuf)
        m = nl.ndarray((P, N), dtype=b.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=s, src=at[k * P:(k + 1) * P, :])
        nisa.dma_copy(dst=m, src=b[k * P:(k + 1) * P, :])
        nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=k > 0)
    c = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c, src=ps, engine=nisa.engine.vector)  # PSUM -> SBUF
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=c)
    return out


def activation(a, op="relu"):
    """out = op(a) for a[128, F] fp32 on ScalarE."""
    f = {"relu": nl.relu, "silu": nl.silu, "gelu": nl.gelu, "exp": nl.exp, "square": nl.square}[op]
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    y = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.activation(dst=y, op=f, data=x)
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y)
    return out


def stream_shape(a, parts=128, cols=2048, strided=False):
    """Read a[parts, n * cols] (fp32) in n tiles of [parts, cols], one DMA per tile, into an SBUF ring.

    strided=False: a is given as [n, parts, cols], so one tile is one contiguous run of parts * cols * 4 bytes.
    strided=True:  a is given as [parts, n * cols], so one tile is `parts` separate runs of cols * 4 bytes.
    Only `parts` of the 128 partitions receive data, so only the DMA engines that serve them work.
    Returns acc[parts, 1] = sum of column 0 of every tile.
    """
    n = a.shape[0] if not strided else a.shape[1] // cols
    ring = nl.ndarray((parts, 8, cols), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((parts, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for i in range(n):
        src = a[:, i * cols:(i + 1) * cols] if strided else a[i]
        nisa.dma_copy(dst=ring[:, i % 8, :], src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync if i % 2 == 0 else nisa.engine.scalar)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=ring[:, i % 8, 0:1], op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((parts, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=acc)
    return out
