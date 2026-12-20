# SPDX-License-Identifier: Apache-2.0
# Adapted from merlin/serving/ergo/neuron/ops/moe_ffn_nki.py of https://github.com/uw-syfi/merlin
# (commit 51d5244, Apache License 2.0, http://www.apache.org/licenses/LICENSE-2.0). Changes: one expert with static DMA
# offsets, no per-channel scales, an activation switch, probes without weight DMA or with 2-column matmuls, and
# switches for the DMA schedule. Unlike the rest of this repository (MIT-0), this file is under Apache-2.0.
"""One routed expert, decode shapes, on one LNC2 logical core (grid [2], each program owns I/2 columns).
Same layout as Merlin's MoE kernel: tokens on the partitions, the weights as the moving operand, 8-deep weight rings
on two DMA queues. Outputs are not checked; only the time is used. The `act` switch:
  relu2   z = x@Wup;            h = relu(z)^2                  (2 weight matrices, Ergo)
  swiglu  z = x@Wup, g = x@Wg;  h = silu(g) * z                (3 weight matrices)
  probes: load = 'full' | 'noload' (no weight DMA: compute side only) | 'thin' (matmuls stream 2 columns: DMA side)
Environment (read at trace time): EXP_ACT relu2|swiglu, EXP_LOAD full|noload|thin, EXP_Q q2|sync (weight DMA trigger queues),
  EXP_CHUNK 0|1 (square per 512-column chunk),
  EXP_UPRUN bytes per partition of one up-weight DMA (default 2048), EXP_DNB down row blocks per DMA (default 1).
Inputs are random FP8 bytes."""
import os
import nki.isa as nisa
import nki.language as nl

P, CW, HQ = 128, 512, 2048
UP_RUN, NR_UP, NR_DN = 2048, 8, 8
QUEUES = (nisa.engine.sync, nisa.engine.scalar)


def expert(x, up, gate, down):
    act, load = os.environ.get("EXP_ACT", "relu2"), os.environ.get("EXP_LOAD", "full")
    qmode = os.environ.get("EXP_Q", "q2")
    queues = {"q2": QUEUES, "sync": (nisa.engine.sync,)}[qmode]
    H = down.shape[1]
    Tb = x.shape[0]
    I = up.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    Ih = I // nprog
    KB, IBh, NQ, NCU = H // P, Ih // P, H // HQ, (Ih + CW - 1) // CW
    f8, bf16, f32 = nl.float8_e4m3, nl.bfloat16, nl.float32
    nk = max(1, min(KB, int(os.environ.get('EXP_UPRUN', str(UP_RUN))) // Ih))
    DNB = int(os.environ.get('EXP_DNB', '1'))  # down row blocks per DMA
    y = nl.ndarray((nprog * Tb, H), dtype=f32, buffer=nl.shared_hbm)
    upw, gw, dnw = up.view(f8), gate.view(f8), down.view(f8)
    upf, gf, dnf = upw.reshape((H * I,)), gw.reshape((H * I,)), dnw.reshape((I * H,))
    mw = (lambda cw: 2) if load == "thin" else (lambda cw: cw)

    def wdma(dst, flat, offset, pattern, q):
        if load != "noload":
            nisa.dma_copy(dst=dst, src=flat.ap(pattern=pattern, offset=offset), dge_mode=nisa.dge_mode.hwdge, engine=q)

    x_sb = nl.ndarray((Tb, H), dtype=bf16, buffer=nl.sbuf)
    xT = nl.ndarray((P, KB, Tb), dtype=bf16, buffer=nl.sbuf)
    w_up = nl.ndarray((P, NR_UP, nk * Ih), dtype=f8, buffer=nl.sbuf)
    w_g = nl.ndarray((P, NR_UP, nk * Ih), dtype=f8, buffer=nl.sbuf)
    w_dn = nl.ndarray((P, NR_DN, DNB * HQ), dtype=f8, buffer=nl.sbuf)
    hr = nl.ndarray((Tb, Ih), dtype=f32, buffer=nl.sbuf)
    hb = nl.ndarray((Tb, Ih), dtype=bf16, buffer=nl.sbuf)
    hT = nl.ndarray((P, IBh, Tb), dtype=bf16, buffer=nl.sbuf)
    y_sb = nl.ndarray((Tb, H), dtype=f32, buffer=nl.sbuf)
    if load == "noload":
        nisa.memset(dst=w_up, value=0.0); nisa.memset(dst=w_g, value=0.0); nisa.memset(dst=w_dn, value=0.0)
    nisa.dma_copy(dst=x_sb, src=x, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)

    Ts = Tb + Tb % 2
    tpb = 1024 // Ts
    for k0 in range(0, KB, tpb):
        n = min(tpb, KB - k0)
        ps_t = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
        for k in range(n):
            nisa.nc_transpose(dst=ps_t[:, k * Ts:k * Ts + Tb], data=x_sb[:, (k0 + k) * P:(k0 + k + 1) * P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=xT[:, k0:k0 + n, :], src=ps_t.reshape((P, n, Ts))[:, :, 0:Tb], engine=nisa.engine.vector)

    # up (and gate): weight row blocks stream once through TensorE, accumulate over H/128 tiles in PSUM
    ps_u = [nl.ndarray((Tb, min(CW, Ih - c * CW)), dtype=f32, buffer=nl.psum) for c in range(NCU)]
    ps_g = [nl.ndarray((Tb, min(CW, Ih - c * CW)), dtype=f32, buffer=nl.psum) for c in range(NCU)] if act == "swiglu" else []
    t = 0
    for g in range(KB // nk):
        r = g % NR_UP
        wdma(w_up[:, r, :], upf, p * H * Ih + g * nk * Ih, [[KB * Ih, P], [1, nk * Ih]], queues[t % len(queues)]); t += 1
        if act == "swiglu":
            wdma(w_g[:, r, :], gf, p * H * Ih + g * nk * Ih, [[KB * Ih, P], [1, nk * Ih]], queues[t % len(queues)]); t += 1
        for j in range(nk):
            kb = g * nk + j
            for c in range(NCU):
                cw = min(CW, Ih - c * CW)
                nisa.nc_matmul(dst=ps_u[c][:, 0:mw(cw)], stationary=xT[:, kb, :], moving=w_up[:, r, j * Ih + c * CW:j * Ih + c * CW + mw(cw)], accumulate=kb > 0)
                if act == "swiglu":
                    nisa.nc_matmul(dst=ps_g[c][:, 0:mw(cw)], stationary=xT[:, kb, :], moving=w_g[:, r, j * Ih + c * CW:j * Ih + c * CW + mw(cw)], accumulate=kb > 0)
    # activation
    for c in range(NCU):
        cw = min(CW, Ih - c * CW)
        if act == "relu2":
            nisa.activation(dst=hr[:, c * CW:c * CW + cw], op=nl.relu, data=ps_u[c])
        else:
            nisa.activation(dst=hr[:, c * CW:c * CW + cw], op=nl.silu, data=ps_g[c])
    if act == "relu2" and os.environ.get("EXP_CHUNK", "0") == "1":
        for c in range(NCU):  # square per 512-column chunk so the transposes can start on chunk 0
            cw = min(CW, Ih - c * CW)
            nisa.tensor_tensor(dst=hb[:, c * CW:c * CW + cw], data1=hr[:, c * CW:c * CW + cw], data2=hr[:, c * CW:c * CW + cw], op=nl.multiply, engine=nisa.engine.vector)
    elif act == "relu2":
        nisa.tensor_tensor(dst=hb, data1=hr, data2=hr, op=nl.multiply, engine=nisa.engine.vector)
    else:
        for c in range(NCU):
            cw = min(CW, Ih - c * CW)
            nisa.tensor_tensor(dst=hb[:, c * CW:c * CW + cw], data1=hr[:, c * CW:c * CW + cw], data2=ps_u[c], op=nl.multiply, engine=nisa.engine.vector)
    for i0 in range(0, IBh, tpb):
        n = min(tpb, IBh - i0)
        ps_h = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
        for i in range(n):
            nisa.nc_transpose(dst=ps_h[:, i * Ts:i * Ts + Tb], data=hb[:, (i0 + i) * P:(i0 + i + 1) * P], engine=nisa.engine.tensor)
        for i in range(n):
            nisa.activation(dst=hT[:, i0 + i, :], op=nl.copy, data=ps_h[:, i * Ts:i * Ts + Tb])
    # down
    for q in range(NQ):
        ps_y = [nl.ndarray((Tb, CW), dtype=f32, buffer=nl.psum) for _ in range(HQ // CW)]
        for ib in range(IBh):
            j = q * IBh + ib
            r, sub = (j // DNB) % NR_DN, j % DNB
            if sub == 0:  # DNB consecutive 128-row blocks of one HQ column slice: [P, DNB, HQ] (row stride P*H between blocks)
                wdma(w_dn[:, r, :], dnf, (p * Ih + ib * P) * H + q * HQ, [[H, P], [P * H, DNB], [1, HQ]], queues[(j // DNB) % len(queues)])
            for c in range(HQ // CW):
                nisa.nc_matmul(dst=ps_y[c][:, 0:mw(CW)], stationary=hT[:, ib, :], moving=w_dn[:, r, sub * HQ + c * CW:sub * HQ + c * CW + mw(CW)], accumulate=ib > 0)
        for c in range(HQ // CW):
            nisa.tensor_copy(dst=y_sb[:, q * HQ + c * CW:q * HQ + (c + 1) * CW], src=ps_y[c], engine=nisa.engine.vector)
    nisa.dma_copy(dst=y[p * Tb:(p + 1) * Tb, :], src=y_sb, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    return y
