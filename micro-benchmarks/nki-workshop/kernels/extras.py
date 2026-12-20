"""Follow-up cases: each kernel isolates one question that a chapter raises about the kernels in the other files.

Every kernel keeps the habits of basics.py: inputs and outputs in HBM, one idea per kernel, and a result that
workshop.py compares with NumPy.
"""
import nki.isa as nisa
import nki.language as nl

P = 128
ACTS = {"relu": nl.relu, "silu": nl.silu, "exp": nl.exp, "square": nl.square}


def act_sequence(a, ops=("relu",), reps=256):
    """reps activations of a[128, F] on ScalarE, cycling through ops; out = the last one.

    ops=("relu",) applies the same function every time; ops=("relu", "exp") switches the function on every
    instruction, which shows whether changing the function costs time.
    """
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    y = nl.ndarray((P, 2, a.shape[1]), dtype=a.dtype, buffer=nl.sbuf)
    for i in range(reps):
        nisa.activation(dst=y[:, i % 2, :], op=ACTS[ops[i % len(ops)]], data=x)
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y[:, (reps - 1) % 2, :])
    return out


def two_step(a, scratch, mode="fused"):
    """out = 2 * a + 1 over a[n, 128, F] fp32, as two element-wise steps on VectorE.

    fused: each tile is loaded once, both steps run in SBUF, and the tile is stored once.
    hbm:   the first step runs over every tile and stores 2 * a to scratch in HBM; the second step loads scratch
           again, adds 1 and stores. The arithmetic is the same; the HBM traffic doubles.
    """
    n, _, F = a.shape
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    t = nl.ndarray((P, 4, F), dtype=a.dtype, buffer=nl.sbuf)
    q = (nisa.engine.sync, nisa.engine.scalar)
    if mode == "fused":
        for i in range(n):
            s = t[:, i % 4, :]
            nisa.dma_copy(dst=s, src=a[i], dge_mode=nisa.dge_mode.hwdge, engine=q[i % 2])
            nisa.tensor_scalar(dst=s, data=s, op0=nl.multiply, operand0=2.0, engine=nisa.engine.vector)
            nisa.tensor_scalar(dst=s, data=s, op0=nl.add, operand0=1.0, engine=nisa.engine.vector)
            nisa.dma_copy(dst=out[i], src=s, dge_mode=nisa.dge_mode.hwdge, engine=q[(i + 1) % 2])
        return out
    for src, dst, op, v in ((a, scratch, nl.multiply, 2.0), (scratch, out, nl.add, 1.0)):
        for i in range(n):
            s = t[:, i % 4, :]
            nisa.dma_copy(dst=s, src=src[i], dge_mode=nisa.dge_mode.hwdge, engine=q[i % 2])
            nisa.tensor_scalar(dst=s, data=s, op0=op, operand0=v, engine=nisa.engine.vector)
            nisa.dma_copy(dst=dst[i], src=s, dge_mode=nisa.dge_mode.hwdge, engine=q[(i + 1) % 2])
    return out


def stream_dtype(a):
    """Read a[n, 128, F] of any dtype from HBM tile by tile; out[128, 1] = fp32 sum of column 0 of every tile.

    With the same number of elements, an FP8 input is a quarter of the bytes of an FP32 one.
    """
    n, _, F = a.shape
    ring = nl.ndarray((P, 8, F), dtype=a.dtype, buffer=nl.sbuf)
    c = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for i in range(n):
        nisa.dma_copy(dst=ring[:, i % 8, :], src=a[i], dge_mode=nisa.dge_mode.hwdge,
                      engine=nisa.engine.sync if i % 2 == 0 else nisa.engine.scalar)
        nisa.tensor_copy(dst=c, src=ring[:, i % 8, 0:1], engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=c, op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=acc)
    return out


def matmul_resident(at, b):
    """c = at.T @ b like shapes.matmul_tiled, but with all of b loaded into SBUF once, in [128, N] row tiles.

    matmul_tiled reads b again for every 128-row block of the output; here every byte of at and b crosses the HBM
    link once. b must fit in SBUF: K * N * 2 bytes over 128 partitions.
    """
    K, M = at.shape
    N = b.shape[1]
    q = (nisa.engine.sync, nisa.engine.scalar)
    bs = nl.ndarray((P, K // P, N), dtype=b.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=bs[:, k, :], src=b[k * P:(k + 1) * P, :], dge_mode=nisa.dge_mode.hwdge, engine=q[k % 2])
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    for mi in range(M // P):
        s = nl.ndarray((P, K // P, P), dtype=at.dtype, buffer=nl.sbuf)
        for k in range(K // P):
            nisa.dma_copy(dst=s[:, k, :], src=at[k * P:(k + 1) * P, mi * P:(mi + 1) * P],
                          dge_mode=nisa.dge_mode.hwdge, engine=q[(k + 1) % 2])
        for ni in range(N // 512):
            ps = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            for k in range(K // P):
                nisa.nc_matmul(dst=ps, stationary=s[:, k, :], moving=bs[:, k, ni * 512:(ni + 1) * 512], accumulate=k > 0)
            c = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=c, src=ps, engine=nisa.engine.vector)
            nisa.dma_copy(dst=out[mi * P:(mi + 1) * P, ni * 512:(ni + 1) * 512], src=c)
    return out


def matvec(xt, w, stationary="token", reps=16):
    """y = x @ w for one token, x given as xt[H, 1] and w[H, N] (bf16), with w loaded into SBUF once.

    stationary="token":  the token is the stationary operand [128, 1] and w streams as the moving operand,
                         512 columns per matmul; y comes out as a row [1, N].
    stationary="weight": a [128, 128] block of w is the stationary operand and the token is the moving operand
                         of 1 column; y comes out as a column [N, 1], 128 rows per matmul.
    The product is computed reps times so that the matmuls, not the weight load, decide the difference.
    """
    H, N = w.shape
    KT = H // P
    ws = nl.ndarray((P, KT, N), dtype=w.dtype, buffer=nl.sbuf)
    for k in range(KT):
        nisa.dma_copy(dst=ws[:, k, :], src=w[k * P:(k + 1) * P, :])
    xs = nl.ndarray((P, KT, 1), dtype=xt.dtype, buffer=nl.sbuf)
    for k in range(KT):
        nisa.dma_copy(dst=xs[:, k, :], src=xt[k * P:(k + 1) * P, :])
    if stationary == "token":
        y = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.sbuf)
        for r in range(reps):
            for ni in range(N // 512):
                ps = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.psum)
                for k in range(KT):
                    nisa.nc_matmul(dst=ps, stationary=xs[:, k, :], moving=ws[:, k, ni * 512:(ni + 1) * 512], accumulate=k > 0)
                nisa.tensor_copy(dst=y[:, ni * 512:(ni + 1) * 512], src=ps, engine=nisa.engine.vector)
        out = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=y)
        return out
    y = nl.ndarray((P, N // P), dtype=nl.float32, buffer=nl.sbuf)
    for r in range(reps):
        for ni in range(N // P):
            ps = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
            for k in range(KT):
                nisa.nc_matmul(dst=ps, stationary=ws[:, k, ni * P:(ni + 1) * P], moving=xs[:, k, :], accumulate=k > 0)
            nisa.tensor_copy(dst=y[:, ni:ni + 1], src=ps, engine=nisa.engine.vector)
    out = nl.ndarray((P, N // P), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y)
    return out


def live_blocks(w, idx, mode="contiguous"):
    """Read only the live 128-row blocks of w[R, D]; out[128, 1] = sum of column 0 over the blocks read.

    idx[128, L] (int32) holds, for block j, the row numbers idx[p, j] = 128 * block_j + p.
    contiguous: the block numbers are known when the kernel is compiled (every other block, as in workshop.py),
                so each block is one plain DMA of 128 * D elements.
    indirect:   each block is one indirect DMA whose 128 row addresses come from idx at run time, as they would
                when a router decides the live rows.
    """
    R, D = w.shape
    L = idx.shape[1]
    ix = nl.ndarray((P, L), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ix, src=idx)
    ring = nl.ndarray((P, 4, D), dtype=w.dtype, buffer=nl.sbuf)
    c = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for j in range(L):
        if mode == "contiguous":
            blk = 2 * j
            nisa.dma_copy(dst=ring[:, j % 4, :], src=w[blk * P:(blk + 1) * P, :], dge_mode=nisa.dge_mode.hwdge,
                          engine=nisa.engine.sync if j % 2 == 0 else nisa.engine.scalar)
        else:
            nisa.dma_copy(dst=ring[:, j % 4, :], src=w.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=ix[:, j:j + 1],
                                                          indirect_dim=0), dge_mode=nisa.dge_mode.swdge)
        nisa.tensor_copy(dst=c, src=ring[:, j % 4, 0:1], engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=c, op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=acc)
    return out


def gather_rows_batched(table, idx):
    """Gather 128 * M rows of table[R, S] into out[128, M * S] with one indirect DMA.

    gather_rows moves one row per partition per instruction; here one instruction moves M rows per partition, so
    the fixed cost of the instruction is shared by M rows. The access pattern [[S, 128 * M], [1, S]] numbers the
    rows j = 0 .. 128 * M - 1: row j takes its row number from idx[j % 128, j // 128] (the partitions of idx
    vary fastest) and lands at out[j // M, (j % M) * S:(j % M + 1) * S] (the destination is filled row by row).
    """
    R, S = table.shape
    M = idx.shape[1]
    ix = nl.ndarray((P, M), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ix, src=idx)
    t = nl.ndarray((P, M * S), dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=table.ap(pattern=[[S, P * M], [1, S]], offset=0, vector_offset=ix, indirect_dim=0),
                  dge_mode=nisa.dge_mode.swdge)
    out = nl.ndarray((P, M * S), dtype=table.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=t)
    return out


def count_nonzero(x, reps=16):
    """GpSimd nonzero_with_count over x[128, F] fp32, reps times; out[128, 1] = the count it wrote per partition.

    The instruction writes the indices of the nonzero elements and, after them, their count. On NeuronCore-v3 it
    only covers partitions 0, 16, ..., 112, so the other rows of out keep the -1 they start with.
    """
    F = x.shape[1]
    s = nl.ndarray((P, F), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=s, src=x)
    d = nl.ndarray((P, 2, F + 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=d, value=-1)
    for i in range(reps):
        nisa.nonzero_with_count(dst=d[:, i % 2, :], src=s, index_offset=0, padding_val=-1)
    c = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c, src=d[:, (reps - 1) % 2, F:F + 1], engine=nisa.engine.vector)
    out = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=c)
    return out
