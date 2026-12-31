"""Chapters on whole layers: the FFN expert (ReLU^2 and SwiGLU), reading only some rows, RMSNorm and attention."""
import nki.isa as nisa
import nki.language as nl

P, CW = 128, 512  # partitions; columns of one PSUM bank in fp32


def _rows_to_partitions(xt):
    """xt[K, T] -> SBUF [128, K / 128, T]: the contraction dimension K on the partitions, as TensorE needs it."""
    K, T = xt.shape
    s = nl.ndarray((P, K // P, T), dtype=xt.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=s[:, k, :], src=xt[k * P:(k + 1) * P, :])
    return s


def _project(s, w, c, accumulate_into):
    """accumulate_into[T, 512] = sum_k s[:, k, :].T @ w[k*128:(k+1)*128, c*512:(c+1)*512]."""
    KB = s.shape[1]
    for k in range(KB):
        m = nl.ndarray((P, CW), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, c * CW:(c + 1) * CW])
        nisa.nc_matmul(dst=accumulate_into, stationary=s[:, k, :], moving=m, accumulate=k > 0)


def expert(xt, w_up, w_down, w_gate=None, act="relu2"):
    """y[T, H] = act(x @ w_up [, x @ w_gate]) @ w_down for one expert, x given transposed as xt[H, T] (T <= 128).

    act="relu2":  h = relu(x @ w_up) ** 2               (two weight matrices)
    act="swiglu": h = silu(x @ w_gate) * (x @ w_up)     (three weight matrices)
    1. up:   for every 512-column chunk of the intermediate width I, sum H / 128 matmuls in one PSUM bank.
    2. act:  ScalarE (and VectorE for the product) turns the PSUM chunk into h in SBUF, bf16.
    3. move: h[T, I] -> hT[128, I / 128, T] with TensorE transposes, so I is on the partitions for the next matmul.
    4. down: for every 512-column chunk of H, sum I / 128 matmuls.
    """
    H, T = xt.shape
    I = w_up.shape[1]
    s = _rows_to_partitions(xt)
    hb = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.sbuf)
    for c in range(I // CW):
        pu = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
        _project(s, w_up, c, pu)
        if act == "relu2":
            r = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=r, op=nl.relu, data=pu)
            nisa.tensor_tensor(dst=hb[:, c * CW:(c + 1) * CW], data1=r, data2=r, op=nl.multiply, engine=nisa.engine.vector)
        else:
            pg = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
            _project(s, w_gate, c, pg)
            g = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=g, op=nl.silu, data=pg)
            nisa.tensor_tensor(dst=hb[:, c * CW:(c + 1) * CW], data1=g, data2=pu, op=nl.multiply, engine=nisa.engine.vector)
    hT = nl.ndarray((P, I // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(I // P):
        pt = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=hb[:, j * P:(j + 1) * P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=hT[:, j, :], src=pt, engine=nisa.engine.vector)
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    for c in range(H // CW):
        pd = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
        _project(hT, w_down, c, pd)
        nisa.tensor_copy(dst=y[:, c * CW:(c + 1) * CW], src=pd, engine=nisa.engine.vector)
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y)
    return out


def gather_rows(table, idx):
    """out[128, D] = table[idx[p], :] for every partition p: one indirect DMA reads 128 rows from anywhere.

    The row numbers are data (idx is an int32 [128, 1] input), so the addresses are known only at run time;
    the software DGE builds the descriptors on the device.
    """
    R, D = table.shape
    ix = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ix, src=idx)
    t = nl.ndarray((P, D), dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=table.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=ix, indirect_dim=0),
                  dge_mode=nisa.dge_mode.swdge)
    out = nl.ndarray((P, D), dtype=table.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=t)
    return out


def rmsnorm(x, g):
    """y = x / sqrt(mean(x^2) + 1e-6) * g for x[T, H] (tokens on partitions) and g[T, H] (the weight per row)."""
    T, H = x.shape
    xs = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.sbuf)
    gs = nl.ndarray((T, H), dtype=g.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=x)
    nisa.dma_copy(dst=gs, src=g)
    sq = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    ss = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=xs, reduce_op=nl.add, reduce_res=ss)   # ScalarE: sum of squares
    rr = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=rr, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=1e-6)                 # 1 / sqrt(ss / H + eps)
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=y, data=xs, op0=nl.multiply, operand0=rr, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=y, data1=y, data2=gs, op=nl.multiply, engine=nisa.engine.vector)
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y)
    return out


def attention(qt, kt, v):
    """o = softmax(q @ k.T / sqrt(d)) @ v for one head, without ever storing the [S, S] score matrix.

    qt, kt: [d=128, S] (the head dimension on the partitions), v: [S, d], bf16. S is a multiple of 512.
    For every block of 128 queries, the keys are visited 512 at a time. Each step keeps three running values per
    query row: the largest score so far m, the sum of exponentials l, and the unnormalised output o. When a new block
    raises the maximum, the old l and o are scaled by exp(m_old - m_new) (online softmax), so the result is exact.
    """
    d, S = qt.shape
    scale = 1.0 / float(d) ** 0.5
    out = nl.ndarray((S, d), dtype=nl.float32, buffer=nl.shared_hbm)
    for qi in range(S // P):
        q = nl.ndarray((d, P), dtype=qt.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=q, src=qt[:, qi * P:(qi + 1) * P])
        m = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf); nisa.memset(dst=m, value=-3.0e38)
        l = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf); nisa.memset(dst=l, value=0.0)
        o = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf); nisa.memset(dst=o, value=0.0)
        for kj in range(S // CW):
            k = nl.ndarray((d, CW), dtype=kt.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=k, src=kt[:, kj * CW:(kj + 1) * CW])
            ps = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=q, moving=k)                                   # scores [128 q, 512 k]
            mx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=ps, axis=1)
            mn = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)                           # m_new = max(m, scale * mx)
            nisa.scalar_tensor_tensor(dst=mn, data=mx, op0=nl.multiply, operand0=scale, op1=nl.maximum, operand1=m)
            neg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg, data=mn, op0=nl.multiply, operand0=-1.0, engine=nisa.engine.vector)
            p = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)                         # p = exp(scale * s - m_new)
            rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=p, op=nl.exp, data=ps, bias=neg, scale=scale, reduce_op=nl.add, reduce_res=rs)
            al = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)                          # alpha = exp(m_old - m_new)
            nisa.activation(dst=al, op=nl.exp, data=m, bias=neg)
            nisa.scalar_tensor_tensor(dst=l, data=l, op0=nl.multiply, operand0=al, op1=nl.add, operand1=rs)
            pT = nl.ndarray((P, CW // P, P), dtype=nl.bfloat16, buffer=nl.sbuf)               # p.T, keys on partitions
            for t in range(CW // P):
                pt = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=pt, data=p[:, t * P:(t + 1) * P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=pT[:, t, :], src=pt, engine=nisa.engine.vector)
            po = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.psum)
            for t in range(CW // P):
                vt = nl.ndarray((P, d), dtype=v.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=vt, src=v[kj * CW + t * P:kj * CW + (t + 1) * P, :])
                nisa.nc_matmul(dst=po, stationary=pT[:, t, :], moving=vt, accumulate=t > 0)    # p @ v for this block
            nisa.scalar_tensor_tensor(dst=o, data=o, op0=nl.multiply, operand0=al, op1=nl.add, operand1=po)
            nisa.tensor_copy(dst=m, src=mn, engine=nisa.engine.vector)
        rl = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rl, data=l)
        nisa.tensor_scalar(dst=o, data=o, op0=nl.multiply, operand0=rl, engine=nisa.engine.vector)
        nisa.dma_copy(dst=out[qi * P:(qi + 1) * P, :], src=o)
    return out
