"""Does the Gated DeltaNet (GDN, Qwen3-Next's linear-attention layer) backward compile and
converge on trn2, via plain torch autograd (no NKI custom op, no Triton/fla kernel)? Same
question, same methodology as this example's own mamba2_ssd_bwd.py (Mamba2 SSD), for the other
half of the hybrid-model recurrent-layer backward question.

The two candidate scan implementations under test -- torch_chunk_gated_delta_rule (used for
training / prefill) and torch_recurrent_gated_delta_rule (used for single-token decode, but here
driven over the full sequence to see whether the backward of the plain Python for-loop also
compiles) -- plus l2norm and Qwen3NextRMSNormGated, are copied byte-for-byte from
huggingface/transformers @ 6368664fd8ed7853c222ca878bb3210842a905a2,
src/transformers/models/qwen3_next/modeling_qwen3_next.py (Apache-2.0). This is the "fla not
installed" pure-PyTorch fallback path (decorated with
@use_kernel_func_from_hub_with_fallback(..., "fla") in the source), i.e. einsum/matmul/exp/
cumsum/masked_fill/a batched triangular solve -- no NKI, no Triton.

The ONE deliberate modification vs. the source: torch_chunk_gated_delta_rule's
`if not is_torchdynamo_exporting(): ... torch.linalg.solve_triangular(...) else: <forward
substitution>` branch is replaced by an explicit `ut_solve_mode` argument so this script can pick
whichever branch actually compiles on Neuron (both branches are verbatim from the source, lines
522-532; nothing new was written for either branch). Everything else is unchanged.

The 2-layer GDN-only LM wrapping these functions, and the training loop, is new code (not from
the source), same pattern as mamba2_ssd_bwd.py's TinyHybridLM.

Usage: python3 gdn_bwd.py --seq-lens 512,1024 --kernels chunk,recurrent \
    --steps-chunk 60 --steps-recurrent 15 --result-file /work/result.json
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
# Verbatim from huggingface/transformers @ 6368664fd8ed7853c222ca878bb3210842a905a2,
# src/transformers/models/qwen3_next/modeling_qwen3_next.py.
# License: Apache-2.0 (transformers repo license).
# ---------------------------------------------------------------------------

ACT2FN = {"silu": F.silu}


class Qwen3NextRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, **kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = "silu"

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # Norm before gate
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * ACT2FN[self.activation](gate.to(torch.float32))

        return hidden_states.to(input_dtype)


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state=None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    ut_solve_mode: str = "triangular_solve",
    **kwargs,
):
    """Computes the gated delta rule, by chunking along the sequence dimension.
    Args:
        query: Query tensor of shape [batch_size, sequence_length, num_k_heads, k_head_dim]
        key: Key tensor of shape [batch_size, sequence_length, num_k_heads, k_head_dim]
        value: Value tensor of shape [batch_size, sequence_length, num_v_heads, v_head_dim]. num_v_heads can be equal
            to num_k_heads, same for v_head_dim and k_head_dim.
        g: Decay (in log space) tensor of shape [batch_size, sequence_length, num_v_heads]: the recurrent state is
            multiplied by exp(g) at each step, so entries must be <= 0.
        beta: Beta tensor of shape [batch_size, sequence_length, num_v_heads]
        chunk_size: Size of the chunks along the sequence dimension.
        initial_state: The recurrent state, an optional tensor of shape [batch_size, num_v_heads, k_head_dim, v_head_dim]
        output_final_state: Whether to output the new recurrent state along with the output.
        use_qk_l2norm_in_kernel: If this flag is set to True, query and key vectors are L2-normalized.
        ut_solve_mode: NOT in the original source. Replaces the original
            `if not is_torchdynamo_exporting(): solve_triangular else: forward-substitution` branch
            (source lines 522-532) with an explicit choice, so this script can probe which of the two
            (both verbatim from the source) actually compiles on a given backend. "triangular_solve"
            == the `if` branch; "forward_substitution" == the `else` branch.
    Returns:
        - The output tensor of shape [batch_size, sequence_length, num_v_heads, v_head_dim]
        - Either None or the new recurrent state tensor of shape [batch_size, num_v_heads, k_head_dim, v_head_dim]
    """
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)  # -1 is the padded sequence length
    decay = g  # rename for clarity: argument name must stay "g" to match flash_linear_attention's API

    # Grouped value attention: each query/key head serves num_v_heads // num_k_heads consecutive value heads
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    # Make sure all tensors are fp32 and reshape them to [batch_size, num_*_heads, seqlen, ...]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    # If enabled, normalize query and key vectors (in fp32 to match the FLA library)
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    # And always normalize queries by the head dimension
    scaling = query.shape[-1] ** -0.5
    query = query * scaling

    # Pad sequence length to be a multiple of chunk_size. Padding is described as (left_pad, right_pad) for each dim.
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    # Apply beta to K and V, which is the "learning rate" of the recurrent state for a given token, ie. how much the new
    # state influence the old state. Beta is often normalized to (0, 1) where 0 = no update; 1 = overwrite old state.
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    # Reshape all tensors to chunk the sequence dimension (adds a new dimension of size chunk_size)
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)

    # Create a chunk-sized strictly upper triangular mask, ie. the mask of what a causal chunk may not attend to
    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)

    # Cumulative decay within each chunk (dim 3 is the position inside the chunk). Since decay is in log space,
    # cum_decay[..., t] is the log of a product of decays between the start of the chunk and position t
    cum_decay = decay.cumsum(dim=3)

    # First phase: compute intra-chunk quantities.
    # The pairwise decays: pairwise_decay[..., i, j] = exp(cum_decay_i - cum_decay_j) is the decay accumulated between
    # positions j and i of a chunk. Positive values are masked to -inf before exp to avoid overflow
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
    pairwise_decay = pairwise_decay.exp()  # with the exp, we exit log space, so we can apply this decay to the states

    # Compute auxiliary tensors: the Upper Triangular (ut) transform system and the intra-chunk attn (QK dot product)
    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    # Gated delta attention uses a UT transform to condense several delta rule updates into a few matmuls. After the UT
    # system is solved, we can then compute the new_values (called "u" in the DeltaNet paper) and the decayed keys
    # reading the old state (k_cumdecay). In the update, the part of new_values that the old state already predicts is
    # subtracted out, so that only the correction is written to the recurrent state: this is the delta rule.

    # Not all export targets support the fast triangular solver, so we build the inverse by forward substitution then
    if ut_solve_mode == "triangular_solve":
        new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
        k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)
    elif ut_solve_mode == "forward_substitution":
        ut_system = -ut_system.tril(-1)  # ut_system is masked to only keep the strictly lower triangle
        for i in range(1, chunk_size):
            row = ut_system[..., i, :i].clone()
            sub = ut_system[..., :i, :i].clone()
            ut_system[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        ut_system = ut_system + torch.eye(chunk_size, dtype=ut_system.dtype, device=ut_system.device)
        new_values, k_cumdecay = ut_system @ v_beta, ut_system @ decayed_k_beta
    else:
        raise ValueError(f"unknown ut_solve_mode: {ut_solve_mode}")

    if initial_state is None:
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
    else:
        last_recurrent_state = initial_state.to(new_values)
    core_attn_out = torch.zeros_like(new_values)

    # Apply decay once rather than in each chunk
    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    # Second phase: the sequential scan over chunks
    for i in range(num_chunks):
        # Compute attention output for the current chunk: add the read of the previous recurrent state
        # (inter_chunk_attn) with the within-chunk attention (intra_chunk_attn)
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        # Update the recurrent state: new recurrent state (S_t+1) = decayed old state (S_t * (I-βkk^T)) + update (βvk^T)
        last_recurrent_state = last_recurrent_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    # Discard the final state if not requested
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    # Reshape the output to the orignal shape: flatten the chunk dimension, then drop padding
    core_attn_out = core_attn_out.reshape(padded_output_shape)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    # Convert back to the original shape [batch_size, sequence_length, num_v_heads, v_head_dim] and dtype
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state=None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
):
    """Computes linear attention using the gated delta rule, by iterating over each token in the sequence dimension.
    Same args and return value as torch_chunk_gated_delta_rule, except for `chunk_size` because the sequence dim is not
    chunked."""
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    decay = g  # rename for clarity: argument name must stay "g" to match flash_linear_attention's API

    # Grouped value attention: each query/key head serves num_v_heads // num_k_heads consecutive value heads
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    # Make sure all tensors are fp32 and reshape them to [batch_size, num_*_heads, seqlen, ...]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    # If enabled, normalize query and key vectors (done once in fp32 for better accuracy)
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    # And always normalize queries by the head dimension
    query = query / (query.shape[-1] ** 0.5)

    # Create the storage for the last recurrent state, which will be updated in place. If a previous state is provided,
    # it is the starting point, otherwise start with a zeroed buffer.
    if initial_state is None:
        recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=value.dtype, device=value.device)
    else:
        last_recurrent_state = initial_state.to(value)
    core_attn_out = torch.zeros_like(value)

    # Loop over each token and update the recurrent state
    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        # Decay the recurrent state
        decay_t = decay[:, :, i].exp()[..., None, None]
        last_recurrent_state = last_recurrent_state * decay_t
        # Update the recurrent state with the current token
        beta_t = beta[:, :, i].unsqueeze(-1)
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        # And use it to compute the attention output for the current token
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    # Discard the final state if not requested
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    # Convert back to the original shape [batch_size, sequence_length, num_v_heads, v_head_dim] and dtype
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


# ---------------------------------------------------------------------------
# Minimal GDN-only block + LM (own code, not from the source) wrapping the functions above.
# num_k_heads == num_v_heads (no grouped-value-attention) to keep the wrapper minimal; the
# kernel functions above are unmodified and do support the GQA case, it is just not exercised
# here.
# ---------------------------------------------------------------------------

class GDNBlock(nn.Module):
    def __init__(self, hidden, H, P, chunk, kernel="chunk", ut_solve_mode="triangular_solve", conv_kernel=4):
        super().__init__()
        self.H, self.P, self.chunk, self.K = H, P, chunk, conv_kernel
        self.kernel = kernel
        self.ut_solve_mode = ut_solve_mode
        inner = H * P
        self.in_proj_qkv = nn.Linear(hidden, 3 * inner, bias=False)
        self.in_proj_z = nn.Linear(hidden, inner, bias=False)
        self.in_proj_ba = nn.Linear(hidden, 2 * H, bias=False)
        self.conv1d = nn.Conv1d(3 * inner, 3 * inner, conv_kernel, groups=3 * inner, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(H))
        A = torch.empty(H).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.gated_norm = Qwen3NextRMSNormGated(P, eps=1e-6)
        self.out_proj = nn.Linear(inner, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, u):
        b, l, _ = u.shape
        qkv = self.in_proj_qkv(u)
        z = self.in_proj_z(u)
        ba = self.in_proj_ba(u)
        qkv_t = qkv.transpose(1, 2)
        # causal_conv1d_fn (source lines 337-358), no cache branch: symmetric zero-pad by K-1 then
        # keep only the first seq_len outputs of the convolution.
        conv_out = F.conv1d(qkv_t, self.conv1d.weight, self.conv1d.bias, padding=self.K - 1,
                             groups=3 * self.H * self.P)[..., :l]
        conv_out = F.silu(conv_out).transpose(1, 2)
        q, k, v = conv_out.split(self.H * self.P, dim=-1)
        q = q.reshape(b, l, self.H, self.P)
        k = k.reshape(b, l, self.H, self.P)
        v = v.reshape(b, l, self.H, self.P)
        b_gate, a_gate = ba.split(self.H, dim=-1)
        beta = b_gate.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a_gate.float() + self.dt_bias)

        if self.kernel == "chunk":
            core_attn_out, _ = torch_chunk_gated_delta_rule(
                q, k, v, g=g, beta=beta, chunk_size=self.chunk,
                use_qk_l2norm_in_kernel=True, ut_solve_mode=self.ut_solve_mode,
            )
        elif self.kernel == "recurrent":
            core_attn_out, _ = torch_recurrent_gated_delta_rule(
                q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True,
            )
        else:
            raise ValueError(f"unknown kernel: {self.kernel}")

        z_flat = z.reshape(-1, self.P)
        out_flat = core_attn_out.reshape(-1, self.P)
        gated = self.gated_norm(out_flat, z_flat).reshape(b, l, self.H * self.P)
        out = self.out_proj(gated)
        return self.norm(u + out)


class TinyGDNLM(nn.Module):
    def __init__(self, vocab, hidden, n_layers, H, P, chunk, kernel, ut_solve_mode):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            [GDNBlock(hidden, H, P, chunk, kernel=kernel, ut_solve_mode=ut_solve_mode) for _ in range(n_layers)]
        )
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


def probe_ut_solve_mode(device_str, chunk_size, H):
    """Tries torch.linalg.solve_triangular (fwd+bwd) on a tiny batched unit-lower-triangular
    system on the given device. Returns ("triangular_solve", None) on success, or
    ("forward_substitution", "<exact error text>") if it raised."""
    try:
        dev = torch.device(device_str)
        a = torch.eye(chunk_size, dtype=torch.float32, device=dev)
        a = a.unsqueeze(0).unsqueeze(0).repeat(1, H, 1, 1)
        tril_noise = torch.rand(1, H, chunk_size, chunk_size, device=dev) * 0.01
        a = (a + tril_noise.tril(-1)).requires_grad_(True)
        y = torch.rand(1, H, chunk_size, 8, device=dev, requires_grad=True)
        x = torch.linalg.solve_triangular(a, y, upper=False, unitriangular=True)
        x.sum().backward()
        return "triangular_solve", None
    except Exception:  # noqa: BLE001 -- we want the exact text, then fall back
        return "forward_substitution", traceback.format_exc()


def run_one(device_str, kernel, ut_solve_mode, seq_len, steps, hidden, n_layers, H, P, chunk,
            vocab, batch, period, lr, init_sd):
    dev = torch.device(device_str)
    model = TinyGDNLM(vocab, hidden, n_layers, H, P, chunk, kernel, ut_solve_mode)
    model.load_state_dict(init_sd)
    model = model.to(dev).to(torch.bfloat16)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    inp, tgt = make_data(seq_len, vocab, batch, period, seed=123)
    inp, tgt = inp.to(dev), tgt.to(dev)

    losses, step_times = [], []
    t_compile_start = time.time()
    for step in range(steps):
        t0 = time.time()
        logits = model(inp).float()
        loss = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_val = loss.item()
        dt_step = time.time() - t0
        losses.append(loss_val)
        step_times.append(dt_step)
        print(f"[{device_str}][{kernel}] seq_len={seq_len} step={step} loss={loss_val:.5f} step_s={dt_step:.2f}",
              flush=True)
    device_seen = {p.device.type for p in model.parameters()}
    return {
        "losses": losses,
        "step_times_s": step_times,
        "compile_plus_total_s": time.time() - t_compile_start,
        "first_step_s": step_times[0] if step_times else None,
        "steady_state_mean_s": (sum(step_times[1:]) / max(len(step_times) - 1, 1)) if len(step_times) > 1 else None,
        "param_device_types_seen": sorted(device_seen),
    }


def try_memory_snapshot():
    import subprocess
    try:
        out = subprocess.run(["neuron-monitor", "-n", "1"], capture_output=True, timeout=8, text=True)
        if out.returncode == 0 and out.stdout.strip():
            return {"ok": True, "raw_first_line": out.stdout.strip().splitlines()[0][:2000]}
        return {"ok": False, "reason": f"neuron-monitor exited {out.returncode}, stderr={out.stderr[:500]}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-lens", default="512,1024")
    p.add_argument("--kernels", default="chunk,recurrent")
    p.add_argument("--steps-chunk", type=int, default=60)
    p.add_argument("--steps-recurrent", type=int, default=15)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--vocab", type=int, default=32)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--period", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--result-file", default=os.environ.get("RL_RESULT_FILE", "/work/result.json"))
    a = p.parse_args()

    H, P = a.heads, a.head_dim
    env_flag = os.environ.get("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS")
    result = {
        "env": {
            "TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS": env_flag,
            "torch_version": torch.__version__,
        },
        "config": vars(a),
        "memory_snapshot_before": try_memory_snapshot(),
        "ut_solve_probe": {},
        "seq_len_results": {},
    }
    try:
        import torch_neuronx  # noqa: F401
        result["env"]["torch_neuronx_platform_target"] = torch_neuronx.utils.get_platform_target()
    except Exception as e:  # noqa: BLE001
        result["env"]["torch_neuronx_import_error"] = f"{type(e).__name__}: {e}"

    # Decide, once, whether torch.linalg.solve_triangular (fwd+bwd) works on the "neuron" device.
    # If not, fall back to the source's own alternative branch (forward substitution, source lines
    # 526-531) and record the exact error that made us switch.
    mode_neuron, err_neuron = probe_ut_solve_mode("neuron", a.chunk, H)
    result["ut_solve_probe"]["neuron"] = {"mode": mode_neuron, "error": err_neuron}
    print(f"[PROBE] neuron ut_solve_mode={mode_neuron}" + (f" (fallback reason below)" if err_neuron else ""),
          flush=True)
    if err_neuron:
        print(f"[PROBE] neuron solve_triangular error:\n{err_neuron}", flush=True)
    # CPU is only used as the ground-truth comparison, but use the SAME mode as device so the two
    # loss trajectories are directly comparable (both branches are mathematically equivalent).
    ut_solve_mode = mode_neuron

    torch.manual_seed(42)
    ref_model = TinyGDNLM(a.vocab, a.hidden, a.layers, H, P, a.chunk, kernel="chunk", ut_solve_mode=ut_solve_mode)
    init_sd = {k: v.clone() for k, v in ref_model.state_dict().items()}

    kernels = [k for k in a.kernels.split(",") if k]
    seq_lens = [int(s) for s in a.seq_lens.split(",") if s]

    for kernel in kernels:
        steps = a.steps_chunk if kernel == "chunk" else a.steps_recurrent
        for seq_len in seq_lens:
            key = f"{kernel}_seq{seq_len}"
            entry = {"seq_len": seq_len, "kernel": kernel, "steps": steps, "ut_solve_mode": ut_solve_mode}
            try:
                entry["device"] = run_one("neuron", kernel, ut_solve_mode, seq_len, steps, a.hidden, a.layers,
                                           H, P, a.chunk, a.vocab, a.batch, a.period, a.lr, init_sd)
                entry["device_ok"] = True
            except Exception:
                entry["device_ok"] = False
                entry["device_error"] = traceback.format_exc()
                print(f"[FAIL] neuron {key}\n{entry['device_error']}", flush=True)

            try:
                entry["cpu"] = run_one("cpu", kernel, ut_solve_mode, seq_len, steps, a.hidden, a.layers,
                                        H, P, a.chunk, a.vocab, a.batch, a.period, a.lr, init_sd)
                entry["cpu_ok"] = True
            except Exception:
                entry["cpu_ok"] = False
                entry["cpu_error"] = traceback.format_exc()
                print(f"[FAIL] cpu {key}\n{entry['cpu_error']}", flush=True)

            if entry.get("device_ok") and entry.get("cpu_ok"):
                dl, cl = entry["device"]["losses"], entry["cpu"]["losses"]
                n0 = min(5, len(dl), len(cl))
                entry["first_steps_abs_diff"] = [abs(dl[i] - cl[i]) for i in range(n0)]
                entry["device_loss_decreased"] = dl[-1] < dl[0]
                entry["cpu_loss_decreased"] = cl[-1] < cl[0]
                entry["device_last_mean10"] = sum(dl[-min(10, len(dl)):]) / len(dl[-min(10, len(dl)):])
                entry["cpu_last_mean10"] = sum(cl[-min(10, len(cl)):]) / len(cl[-min(10, len(cl)):])

            result["seq_len_results"][key] = entry
            # write incrementally so a later crash doesn't lose earlier combos' results
            with open(a.result_file, "w") as f:
                json.dump(result, f, indent=2)

    result["memory_snapshot_after"] = try_memory_snapshot()
    with open(a.result_file, "w") as f:
        json.dump(result, f, indent=2)

    any_device_ok = any(v.get("device_ok") for v in result["seq_len_results"].values())
    # "[GDN-DONE]", not "[RESULT]": see the matching comment in mamba2_ssd_bwd.py.
    print(f"[GDN-DONE] any_device_ok={any_device_ok} kernels={a.kernels} seq_lens={a.seq_lens} "
          f"ut_solve_mode={ut_solve_mode} result_file={a.result_file}")
    print("[DONE] gdn_bwd finished")


if __name__ == "__main__":
    main()
