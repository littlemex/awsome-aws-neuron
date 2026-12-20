"""Primitive micro-kernels for the roofline story (one LNC2 logical core, grid [2], both programs do the same work).
PRIM selects the kernel; parameters come from the environment (read at trace time):
  nop     : nothing but the memset and the output DMA that every case has (the fixed cost to subtract)
  dma     : stream B bytes HBM->SBUF in blocks of S bytes/partition over Q trigger queues, ring of 8 (no compute)
  mm      : N matmuls, stationary [128, TB] bf16, moving [128, COLS] (DT=bf16|fp8), data already in SBUF
  act     : N ScalarE activations OP over [128, F] read from SRC=sbuf|psum
  vec     : N VectorE tensor_tensor multiplies over [128, F] in DT=fp32|bf16
  fuse    : up matmul [TB, 512] x 64 tiles then relu: MODE=fused (ScalarE reads PSUM) | hbm (PSUM->SBUF->HBM->SBUF->ScalarE)
  par     : independent TensorE and ScalarE work, MODE=mm | act | both
  rms     : RMSNorm over H=8192 for TB tokens, tokens on partitions, DT=fp32|bf16
  rgate   : residual gate h = a*x + b*h over H=8192 for TB tokens, LAYOUT=tok|ch, FUSE=0|1, DT=fp32|bf16
Every kernel only measures time: inputs are constants and the output is not checked.
"""
import os
import nki.isa as nisa
import nki.language as nl

P = 128
E = os.environ.get


def prim(a, b):
    kind = E("PRIM", "dma")
    f32, bf16, f8 = nl.float32, nl.bfloat16, nl.float8_e4m3
    out = nl.ndarray((2 * P, 512), dtype=f32, buffer=nl.shared_hbm)
    p = nl.program_id(0) if nl.program_ndim() else 0
    o_sb = nl.ndarray((P, 512), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=o_sb, value=0.0)
    if kind == "nop":
        pass  # only the fixed part every kernel has: the memset above and the output DMA below
    elif kind == "dma":
        S, Q, B = int(E("S", "2048")), int(E("Q", "2")), int(E("B", str(32 << 20)))
        qs = (nisa.engine.sync, nisa.engine.scalar, nisa.engine.gpsimd)[:Q]
        n = B // (P * S)
        ring = nl.ndarray((P, 8, S), dtype=f8, buffer=nl.sbuf)
        flat = a.view(f8).reshape((a.shape[0] * a.shape[1],))
        sink = nl.ndarray((P, 8, 4), dtype=f8, buffer=nl.sbuf)
        for i in range(n):
            nisa.dma_copy(dst=ring[:, i % 8, :], src=flat.ap(pattern=[[S, P], [1, S]], offset=(p * n + i) * P * S),
                          dge_mode=nisa.dge_mode.hwdge, engine=qs[i % Q])
            # read 4 bytes of every block so the transfer is live (the copy costs ~0.1 us on GpSimd, off the DMA path)
            nisa.tensor_copy(dst=sink[:, i % 8, :], src=ring[:, i % 8, 0:4], engine=nisa.engine.gpsimd)
        nisa.tensor_copy(dst=o_sb[:, 0:32], src=sink.reshape((P, 32)), engine=nisa.engine.vector)
    elif kind == "mm":
        N, TB, COLS = int(E("N", "512")), int(E("TB", "1")), int(E("COLS", "512"))
        dt = f8 if E("DT", "bf16") == "fp8" else bf16
        st = nl.ndarray((P, TB), dtype=bf16, buffer=nl.sbuf); nisa.memset(dst=st, value=0.0)
        mv = nl.ndarray((P, 4, COLS), dtype=dt, buffer=nl.sbuf); nisa.memset(dst=mv, value=0.0)
        ps = nl.ndarray((TB, COLS), dtype=f32, buffer=nl.psum)
        for i in range(N):
            nisa.nc_matmul(dst=ps, stationary=st, moving=mv[:, i % 4, :], accumulate=i > 0)
        nisa.tensor_copy(dst=o_sb[0:TB, 0:min(512, COLS)], src=ps[:, 0:min(512, COLS)], engine=nisa.engine.vector)
    elif kind == "act":
        N, F, OP, SRC = int(E("N", "256")), int(E("F", "512")), E("OP", "relu"), E("SRC", "sbuf")
        op = {"relu": nl.relu, "silu": nl.silu, "gelu": nl.gelu, "exp": nl.exp, "copy": nl.copy, "square": nl.square, "tanh": nl.tanh}[OP]
        src = nl.ndarray((P, F), dtype=f32, buffer=nl.psum if SRC == "psum" else nl.sbuf)
        if SRC == "psum":
            st = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf); nisa.memset(dst=st, value=0.0)
            mv = nl.ndarray((P, F), dtype=bf16, buffer=nl.sbuf); nisa.memset(dst=mv, value=0.0)
            nisa.nc_matmul(dst=src, stationary=st, moving=mv, accumulate=False)
        else:
            nisa.memset(dst=src, value=0.5)
        dst = nl.ndarray((P, 2, F), dtype=f32, buffer=nl.sbuf)
        for i in range(N):
            nisa.activation(dst=dst[:, i % 2, :], op=op, data=src)
        nisa.tensor_copy(dst=o_sb[:, 0:min(512, F)], src=dst[:, 0, 0:min(512, F)], engine=nisa.engine.vector)
    elif kind == "vec":
        N, F = int(E("N", "256")), int(E("F", "2048"))
        dt = bf16 if E("DT", "fp32") == "bf16" else f32
        x = nl.ndarray((P, F), dtype=dt, buffer=nl.sbuf); nisa.memset(dst=x, value=0.5)
        y = nl.ndarray((P, 2, F), dtype=dt, buffer=nl.sbuf)
        for i in range(N):
            nisa.tensor_tensor(dst=y[:, i % 2, :], data1=x, data2=x, op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_copy(dst=o_sb[:, 0:512], src=y[:, 0, 0:512], engine=nisa.engine.vector)
    elif kind == "par":
        # independent TensorE and ScalarE work: MODE=mm | act | both (both issued in the same kernel, no data dependency)
        MODE, N = E("MODE", "both"), int(E("N", "256"))
        st = nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf); nisa.memset(dst=st, value=0.0)
        mv = nl.ndarray((P, 512), dtype=bf16, buffer=nl.sbuf); nisa.memset(dst=mv, value=0.0)
        ps = nl.ndarray((1, 512), dtype=f32, buffer=nl.psum)
        src = nl.ndarray((P, 512), dtype=f32, buffer=nl.sbuf); nisa.memset(dst=src, value=0.5)
        dst = nl.ndarray((P, 2, 512), dtype=f32, buffer=nl.sbuf)
        for i in range(N):
            if MODE in ("mm", "both"):
                nisa.nc_matmul(dst=ps, stationary=st, moving=mv, accumulate=i > 0)
            if MODE in ("act", "both"):
                nisa.activation(dst=dst[:, i % 2, :], op=nl.relu, data=src)
        if MODE in ("act", "both"):
            nisa.tensor_copy(dst=o_sb, src=dst[:, 0, :], engine=nisa.engine.vector)
        if MODE in ("mm", "both"):
            nisa.tensor_copy(dst=o_sb[0:1, :], src=ps, engine=nisa.engine.vector)
    elif kind == "rms":
        # RMSNorm over H for TB tokens (tokens on partitions): ss = sum(x^2) (ScalarE square + reduce), r = rsqrt(ss/H),
        # y = x * r * g (VectorE). DT=fp32|bf16 for x and y. N repetitions.
        TB, H, N = int(E("TB", "128")), int(E("H", "8192")), int(E("N", "16"))
        dt = bf16 if E("DT", "fp32") == "bf16" else f32
        x = nl.ndarray((TB, H), dtype=dt, buffer=nl.sbuf); nisa.memset(dst=x, value=0.5)
        g = nl.ndarray((TB, H), dtype=dt, buffer=nl.sbuf); nisa.memset(dst=g, value=1.0)
        sq = nl.ndarray((TB, H), dtype=dt, buffer=nl.sbuf)
        ss = nl.ndarray((TB, 1), dtype=f32, buffer=nl.sbuf)
        rr = nl.ndarray((TB, 1), dtype=f32, buffer=nl.sbuf)
        y = nl.ndarray((TB, 2, H), dtype=dt, buffer=nl.sbuf)
        for i in range(N):
            nisa.activation_reduce(dst=sq, op=nl.square, data=x, reduce_op=nl.add, reduce_res=ss)
            nisa.activation(dst=rr, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=None)
            nisa.tensor_scalar(dst=y[:, i % 2, :], data=x, op0=nl.multiply, operand0=rr, engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=y[:, i % 2, :], data1=y[:, i % 2, :], data2=g, op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_copy(dst=o_sb[0:TB, :], src=y[:, 0, 0:512], engine=nisa.engine.vector)
    elif kind == "rgate":
        # residual gate h = a*x + b*h over [TB, H] (a, b per channel, precomputed): two VectorE passes, DT=fp32|bf16, N reps
        # LAYOUT=tok: tokens on partitions [TB, H] (TB of 128 lanes busy); LAYOUT=ch: channels on partitions [128, H/128*TB].
        # FUSE=1: second and third pass fused into one scalar_tensor_tensor (h*b + t1, b scalar).
        TB, H, N = int(E("TB", "128")), int(E("H", "8192")), int(E("N", "16"))
        dt = bf16 if E("DT", "fp32") == "bf16" else f32
        R, F = (P, H // P * TB) if E("LAYOUT", "tok") == "ch" else (TB, H)
        x = nl.ndarray((R, F), dtype=dt, buffer=nl.sbuf); nisa.memset(dst=x, value=0.5)
        h = nl.ndarray((R, F), dtype=dt, buffer=nl.sbuf); nisa.memset(dst=h, value=0.5)
        ca = nl.ndarray((R, F), dtype=dt, buffer=nl.sbuf); nisa.memset(dst=ca, value=0.7)
        cb = nl.ndarray((R, F), dtype=dt, buffer=nl.sbuf); nisa.memset(dst=cb, value=0.7)
        t1 = nl.ndarray((R, F), dtype=dt, buffer=nl.sbuf)
        for i in range(N):
            nisa.tensor_tensor(dst=t1, data1=x, data2=ca, op=nl.multiply, engine=nisa.engine.vector)
            if E("FUSE", "0") == "1":
                nisa.scalar_tensor_tensor(dst=h, data=h, op0=nl.multiply, operand0=0.7, op1=nl.add, operand1=t1)
            else:
                nisa.tensor_tensor(dst=h, data1=h, data2=cb, op=nl.multiply, engine=nisa.engine.vector)
                nisa.tensor_tensor(dst=h, data1=h, data2=t1, op=nl.add, engine=nisa.engine.vector)
        w = min(512, F)
        nisa.tensor_copy(dst=o_sb[0:R, 0:w], src=h[:, 0:w], engine=nisa.engine.vector)
    elif kind == "fuse":
        TB, MODE, KB = int(E("TB", "128")), E("MODE", "fused"), 64
        st = nl.ndarray((P, KB, TB), dtype=bf16, buffer=nl.sbuf); nisa.memset(dst=st, value=0.0)
        mv = nl.ndarray((P, 4, 512), dtype=f8, buffer=nl.sbuf); nisa.memset(dst=mv, value=0.0)
        ps = nl.ndarray((TB, 512), dtype=f32, buffer=nl.psum)
        for kb in range(KB):
            nisa.nc_matmul(dst=ps, stationary=st[:, kb, :], moving=mv[:, kb % 4, :], accumulate=kb > 0)
        h = nl.ndarray((TB, 512), dtype=f32, buffer=nl.sbuf)
        if MODE == "fused":
            nisa.activation(dst=h, op=nl.relu, data=ps)
        else:
            z = nl.ndarray((TB, 512), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=z, src=ps, engine=nisa.engine.vector)
            nisa.dma_copy(dst=b[p * P:p * P + TB, :], src=z, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            z2 = nl.ndarray((TB, 512), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=z2, src=b[p * P:p * P + TB, :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.activation(dst=h, op=nl.relu, data=z2)
        nisa.tensor_copy(dst=o_sb[0:TB, :], src=h, engine=nisa.engine.vector)
    nisa.dma_copy(dst=out[p * P:(p + 1) * P, :], src=o_sb, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    return out
