"""Does the Mamba2 SSD (chunked scan) backward compile and converge on trn2, via plain torch
autograd (no NKI custom op)?

The scan itself (segmented_causal_conv1d / chunked_ssd_scan) is copied verbatim from
littlemex/vllm-neuron @ b794a079, vllm_neuron/model/nemotron_h/ssd.py (Apache-2.0) -- it is a pure
PyTorch implementation (einsum/cumsum/exp/masked_fill/conv1d), the "light" half of the two-part
hybrid-model recurrent-layer backward question this example answers (see gdn_bwd.py for the other
half, Gated DeltaNet). This script wraps it in a tiny 2-layer Mamba2-only LM, trains it on a fixed
synthetic periodic-token sequence with plain backward()+AdamW, once on device "neuron" and once on
"cpu" with an IDENTICAL initial state dict (same bf16 weights), and compares the loss trajectories.

Usage: python3 mamba2_ssd_bwd.py --seq-lens 512,1024 --steps 60 --result-file /work/result.json
"""
import argparse
import json
import math
import os
import time
import traceback

os.environ.setdefault("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Verbatim from littlemex/vllm-neuron @ b794a079, vllm_neuron/model/nemotron_h/ssd.py
# (that file's own header is "# SPDX-License-Identifier: Apache-2.0"; the repository's NOTICE
# file reads:
#
#   Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Both functions' bodies, signatures, inline comments and docstrings are copied byte-for-byte.
# The only change is mechanical: the source file's other, unrelated functions and the class whose
# method calls them are not copied, since this example only needs these two standalone functions.
# ---------------------------------------------------------------------------

def segmented_causal_conv1d(xBC_t, conv_weight, conv_bias, kernel_size, groups,
                            conv_state=None, is_continuation=None, valid_len=None):
    """Depthwise causal conv1d for (segmented) Mamba2 prefill. SINGLE SOURCE OF TRUTH shared by the
    model (NemotronHMamba2Mixer.forward_prefill) and the CPU test, so the shipped conv-history carry
    and the tested one cannot silently diverge.

    xBC_t[b, conv_dim, seq] (conv_dim to avoid colliding with the Mamba2 C matrix). Returns
    (conv_out[b, conv_dim, seq], new_conv_state[b, conv_dim, kernel_size-1]) where new_conv_state is
    the last (kernel_size-1) RAW conv inputs carried to the next segment / decode.

    conv_state is None for a single-shot prefill (fresh: a kernel_size-1 zero left-pad). For a
    segment, conv_state is the previous segment's new_conv_state and is_continuation is a runtime
    {0,1} mask (0 on the FIRST segment): the history is `conv_state * is_continuation`, so the first
    segment degenerates to the fresh zero-left-pad and a continuation segment prepends the real
    history. GRAPH-STATIC: no Python branch on a runtime value -- is_continuation is tensor arithmetic.

    valid_len (runtime scalar tensor) is the number of REAL tokens; Neuron pads a prefill up to a
    fixed bucket width with a contiguous suffix of pad tokens, so `seq` can exceed the real length.
    new_conv_state must be the last (kernel_size-1) real conv inputs, NOT the padded tail. It is
    gathered from cat(history, xBC_t) at indices `valid_len + [0..K-2]`: for a full (unpadded) segment
    valid_len==seq and this is the last K-1 of xBC_t; for a padded segment it is the real tail; for a
    segment shorter than K-1 the low indices fall into the (zero or history) prefix. valid_len=None
    keeps the simple `last K-1` behaviour (CPU tests that build exact-length segments).
    """
    K = kernel_size
    if conv_state is None:
        hist = torch.zeros(*xBC_t.shape[:-1], K - 1, dtype=xBC_t.dtype, device=xBC_t.device)
        out = F.conv1d(xBC_t, conv_weight, conv_bias, padding=K - 1, groups=groups)[..., :xBC_t.shape[-1]]
    else:
        hist = conv_state.to(xBC_t.dtype) * is_continuation.to(xBC_t.dtype)
        out = F.conv1d(torch.cat([hist, xBC_t], dim=-1), conv_weight, conv_bias, groups=groups)
    full = torch.cat([hist, xBC_t], dim=-1)                            # [b, conv_dim, (K-1)+seq]
    if valid_len is None:
        new_conv_state = full[..., -(K - 1):]                          # always [b, conv_dim, K-1]
    else:
        idx = valid_len.reshape(()).long() + torch.arange(K - 1, device=xBC_t.device)
        new_conv_state = torch.index_select(full, -1, idx)             # real last K-1 (pad-safe)
    return out, new_conv_state


def chunked_ssd_scan(x, B, C, dt, A, D, chunk_size, ssm_state0=None):
    """Chunked Mamba2 SSD prefill. Splits the sequence into T = ceil(l / chunk_size) chunks and
    replaces the single O(l^2) quadratic scan with two BOUNDED attention-form passes:

      intra: each chunk's diagonal block (chunk_size x chunk_size), batched over T chunks
      inter: state passing across chunks, solved in CLOSED FORM on the chunk axis (T x T)

    No l-length Python loop (avoids neuronx-cc NCC_IFML902) and no strided chunk split -- the chunk
    axis is a CONTIGUOUS reshape after right-padding l up to a multiple of chunk_size with dt=0
    (avoids NCC_IBCG901). Compute/memory O(l * chunk_size + T^2). Mathematically identical to the
    sequential 1-step recurrence and the quadratic form (test_chunked_ssd_matches_sequential).
    Supports a prefix state ssm_state0[b,H,P,N], which enables continuation prefill.

    Shapes: x[b,l,H,P], B/C[b,l,H,N], dt[b,l,H], A[H] (<=0), D[H]. Returns (y[b,l,H,P], h[b,H,P,N]).
    """
    b, l, H, P = x.shape
    N = B.shape[-1]
    cs = chunk_size
    if l <= 0:   # ValueError (not assert): survives `python -O`, which strips asserts.
        raise ValueError("chunked_ssd_scan requires a non-empty sequence")
    Lp = ((l + cs - 1) // cs) * cs
    T = Lp // cs
    pad = Lp - l

    def _pad(t):
        if pad == 0:
            return t
        shp = list(t.shape)
        shp[1] = pad
        return torch.cat([t, torch.zeros(shp, dtype=t.dtype, device=t.device)], dim=1)

    # Contiguous reshape into [b, T, chunk, ...] (NOT a strided view).
    xc = _pad(x).reshape(b, T, cs, H, P)
    Bc = _pad(B).reshape(b, T, cs, H, N)
    Cc = _pad(C).reshape(b, T, cs, H, N)
    dtc = _pad(dt).reshape(b, T, cs, H)
    dt_src = dtc.permute(0, 1, 3, 2)                                  # [b,T,H,cs] weight at source
    # In-chunk cumulative decay exponent A * cumsum(dt); <= 0 since A <= 0, dt >= 0.
    At = (torch.cumsum(dtc, dim=2) * A).permute(0, 1, 3, 2)           # [b,T,H,cs]

    ar = torch.arange(cs, device=x.device)
    causal = (ar[:, None] >= ar[None, :])
    expo = (At.unsqueeze(-1) - At.unsqueeze(-2)).masked_fill(~causal.view(1, 1, 1, cs, cs), float("-inf"))
    M = torch.einsum('btihn,btjhn->bthij', Cc, Bc) * torch.exp(expo) * dt_src.unsqueeze(-2)
    y_diag = torch.einsum('bthij,btjhp->btihp', M, xc)

    wc = torch.exp(At[..., -1:] - At) * dt_src
    states = torch.einsum('bthi,btihp,btihn->bthpn', wc, xc, Bc)

    log_gamma = At[..., -1]
    G_inc = torch.cumsum(log_gamma, dim=1)
    G_exc = G_inc - log_gamma
    arT = torch.arange(T, device=x.device)
    strict = (arT[:, None] > arT[None, :])
    chunk_decay = (G_exc.permute(0, 2, 1).unsqueeze(-1) - G_inc.permute(0, 2, 1).unsqueeze(-2))
    chunk_decay = torch.exp(chunk_decay.masked_fill(~strict.view(1, 1, T, T), float("-inf")))
    state_in = torch.einsum('bhck,bkhpn->bchpn', chunk_decay, states)
    if ssm_state0 is not None:
        state_in = state_in + torch.exp(G_exc).unsqueeze(-1).unsqueeze(-1) * ssm_state0.unsqueeze(1)
    y_off = torch.exp(At).permute(0, 1, 3, 2).unsqueeze(-1) * torch.einsum('btihn,bthpn->btihp', Cc, state_in)

    y = (y_diag + y_off).reshape(b, Lp, H, P)[:, :l] + x * D[..., None]
    h = torch.exp(log_gamma[:, -1])[..., None, None] * state_in[:, -1] + states[:, -1]
    return y, h


# ---------------------------------------------------------------------------
# Minimal Mamba2-only block + LM (own code, not from the fork) wrapping the scan above.
# ---------------------------------------------------------------------------

class Mamba2Block(nn.Module):
    def __init__(self, hidden, H, P, N, chunk, conv_kernel=4):
        super().__init__()
        self.H, self.P, self.N, self.chunk, self.K = H, P, N, chunk, conv_kernel
        inner = H * P
        self.conv_dim = inner + 2 * H * N
        self.in_proj = nn.Linear(hidden, self.conv_dim + H, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, conv_kernel, groups=self.conv_dim, bias=True)
        self.A_log = nn.Parameter(torch.zeros(H))
        self.D = nn.Parameter(torch.ones(H))
        self.out_proj = nn.Linear(inner, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, u):
        b, l, _ = u.shape
        proj = self.in_proj(u)
        xBC, dt = proj.split([self.conv_dim, self.H], dim=-1)
        xBC_t = xBC.transpose(1, 2)
        conv_out, _ = segmented_causal_conv1d(xBC_t, self.conv1d.weight, self.conv1d.bias, self.K, self.conv_dim)
        conv_out = F.silu(conv_out).transpose(1, 2)
        x, Bm, Cm = conv_out.split([self.H * self.P, self.H * self.N, self.H * self.N], dim=-1)
        x = x.reshape(b, l, self.H, self.P)
        Bm = Bm.reshape(b, l, self.H, self.N)
        Cm = Cm.reshape(b, l, self.H, self.N)
        dt = F.softplus(dt)
        A = -torch.exp(self.A_log.float())
        # The recurrent scan itself runs in float32 regardless of the model's compute dtype
        # (standard Mamba2 practice: the cumulative decay/state is numerically sensitive); this is
        # made explicit here to avoid a bf16/float32 einsum dtype mismatch.
        y, _h = chunked_ssd_scan(x.float(), Bm.float(), Cm.float(), dt.float(), A, self.D.float(), self.chunk)
        y = y.to(u.dtype).reshape(b, l, self.H * self.P)
        out = self.out_proj(y)
        return self.norm(u + out)


class TinyHybridLM(nn.Module):
    def __init__(self, vocab, hidden, n_layers, H, P, N, chunk):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([Mamba2Block(hidden, H, P, N, chunk) for _ in range(n_layers)])
        self.head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, ids):
        h = self.emb(ids)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


def make_data(seq_len, vocab, batch, period, seed):
    g = torch.Generator().manual_seed(seed)
    base = torch.randint(0, vocab, (period,), generator=g)
    reps = math.ceil((seq_len + 1) / period)
    rows = []
    for i in range(batch):
        row = base.roll(i)
        rows.append(row.repeat(reps)[: seq_len + 1])
    seq = torch.stack(rows)
    return seq[:, :-1].clone(), seq[:, 1:].clone()


def run_one(device_str, seq_len, steps, hidden, n_layers, H, P, N, chunk, vocab, batch, period, lr, init_sd):
    dev = torch.device(device_str)
    model = TinyHybridLM(vocab, hidden, n_layers, H, P, N, chunk)
    model.load_state_dict(init_sd)
    model = model.to(dev).to(torch.bfloat16)
    # A gross sanity check only -- it catches "model.to(dev) silently did nothing", not a CPU
    # fallback of an individual op inside the forward/backward graph (a CPU-fallback op can copy
    # its result back onto a device tensor without ever moving the parameter tensor itself; see
    # fallback_ops/ran_entirely_on_device below, which is the real measurement for that).
    assert all(p.device.type == dev.type for p in model.parameters()), (
        f"model.to({dev}) did not move every parameter: "
        f"{sorted({p.device.type for p in model.parameters()})}"
    )
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    inp, tgt = make_data(seq_len, vocab, batch, period, seed=123)
    inp, tgt = inp.to(dev), tgt.to(dev)
    assert inp.device.type == dev.type and tgt.device.type == dev.type, \
        f"input tensors landed off-device: inp={inp.device} tgt={tgt.device}"

    tn = None
    if device_str == "neuron":
        import torch_neuronx as tn
        tn.clear_op_tracking()

    losses, step_times = [], []
    t_compile_start = time.time()
    for step in range(steps):
        t0 = time.time()
        logits = model(inp).float()
        assert logits.device.type == dev.type, f"logits landed on {logits.device}, not {dev}"
        loss = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_val = loss.item()
        dt_step = time.time() - t0
        losses.append(loss_val)
        step_times.append(dt_step)
        print(f"[{device_str}] seq_len={seq_len} step={step} loss={loss_val:.5f} step_s={dt_step:.2f}", flush=True)

    fallback_ops = None
    if tn is not None:
        tn.synchronize()
        fallback_ops = sorted(set(tn.get_fallback_ops()))

    device_seen = {p.device.type for p in model.parameters()}
    return {
        "losses": losses,
        "step_times_s": step_times,
        "compile_plus_total_s": time.time() - t_compile_start,
        "first_step_s": step_times[0] if step_times else None,
        "steady_state_mean_s": (sum(step_times[1:]) / max(len(step_times) - 1, 1)) if len(step_times) > 1 else None,
        "param_device_types_seen": sorted(device_seen),
        "fallback_ops": fallback_ops,
        "ran_entirely_on_device": (fallback_ops == []) if fallback_ops is not None else None,
    }


def try_memory_snapshot():
    import subprocess
    try:
        out = subprocess.run(["neuron-monitor", "-n", "1"], capture_output=True, timeout=8, text=True)
        if out.returncode == 0 and out.stdout.strip():
            return {"ok": True, "raw_first_line": out.stdout.strip().splitlines()[0][:2000]}
        return {"ok": False, "reason": f"neuron-monitor exited {out.returncode}, stderr={out.stderr[:500]}"}
    except Exception as e:  # noqa: BLE001 -- report, never hide
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-lens", default="512,1024")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--state", type=int, default=16, help="SSM state dim N")
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--vocab", type=int, default=32)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--period", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--result-file", default=os.environ.get("RL_RESULT_FILE", "/work/result.json"))
    a = p.parse_args()

    P_head = a.hidden // a.heads
    env_flag = os.environ.get("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS")
    result = {
        "env": {
            "TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS": env_flag,
            "torch_version": torch.__version__,
        },
        "config": vars(a),
        "memory_snapshot_before": try_memory_snapshot(),
        "seq_len_results": {},
    }
    try:
        import torch_neuronx  # noqa: F401
        result["env"]["torch_neuronx_platform_target"] = torch_neuronx.utils.get_platform_target()
    except Exception as e:  # noqa: BLE001
        result["env"]["torch_neuronx_import_error"] = f"{type(e).__name__}: {e}"

    torch.manual_seed(42)
    ref_model = TinyHybridLM(a.vocab, a.hidden, a.layers, a.heads, P_head, a.state, a.chunk)
    init_sd = {k: v.clone() for k, v in ref_model.state_dict().items()}

    for seq_len in [int(s) for s in a.seq_lens.split(",") if s]:
        entry = {"seq_len": seq_len}
        try:
            entry["device"] = run_one("neuron", seq_len, a.steps, a.hidden, a.layers, a.heads, P_head,
                                       a.state, a.chunk, a.vocab, a.batch, a.period, a.lr, init_sd)
            entry["device_ok"] = True
        except Exception:
            entry["device_ok"] = False
            entry["device_error"] = traceback.format_exc()
            print(f"[FAIL] neuron seq_len={seq_len}\n{entry['device_error']}", flush=True)

        try:
            entry["cpu"] = run_one("cpu", seq_len, a.steps, a.hidden, a.layers, a.heads, P_head,
                                    a.state, a.chunk, a.vocab, a.batch, a.period, a.lr, init_sd)
            entry["cpu_ok"] = True
        except Exception:
            entry["cpu_ok"] = False
            entry["cpu_error"] = traceback.format_exc()
            print(f"[FAIL] cpu seq_len={seq_len}\n{entry['cpu_error']}", flush=True)

        if entry.get("device_ok") and entry.get("cpu_ok"):
            dl, cl = entry["device"]["losses"], entry["cpu"]["losses"]
            n0 = min(5, len(dl), len(cl))
            entry["first_steps_abs_diff"] = [abs(dl[i] - cl[i]) for i in range(n0)]
            entry["device_loss_decreased"] = dl[-1] < dl[0]
            entry["cpu_loss_decreased"] = cl[-1] < cl[0]
            entry["device_last_mean10"] = sum(dl[-10:]) / len(dl[-10:])
            entry["cpu_last_mean10"] = sum(cl[-10:]) / len(cl[-10:])

        result["seq_len_results"][str(seq_len)] = entry
        # write incrementally so a later crash doesn't lose earlier seq_len's result
        with open(a.result_file, "w") as f:
            json.dump(result, f, indent=2)

    result["memory_snapshot_after"] = try_memory_snapshot()
    with open(a.result_file, "w") as f:
        json.dump(result, f, indent=2)

    any_device_ok = any(v.get("device_ok") for v in result["seq_len_results"].values())
    # "[MAMBA2-DONE]", not "[RESULT]": the Job's merge_results.py/result_line.py step prints the
    # one "[RESULT] <json>" line examples/common/run_example.py collects; this script's own line
    # must not collide with that tag.
    print(f"[MAMBA2-DONE] any_device_ok={any_device_ok} seq_lens={a.seq_lens} result_file={a.result_file}")
    print("[DONE] mamba2_ssd_bwd finished")


if __name__ == "__main__":
    main()
