"""FSDP2 precision smoke test on AWS Trainium2 (trn2): is training BF16-only, or does FP8 run?

Shards a small random-init Qwen3-style model with FSDP2 (`torch.distributed.fsdp.fully_shard`,
the FSDP2 API) over the NeuronCores of one trn2.3xlarge, under `torchrun`, and takes a fixed
number of synthetic steps for each precision mode in turn:

  bf16         baseline: bf16 compute, bf16 (sharded) parameters.
  fp32-master  fp32 master weights under FSDP2's mixed-precision policy, bf16 compute -- the
               "FP32 master + BF16 compute" variant, distinct from plain bf16 only if FSDP2's
               `MixedPrecisionPolicy(param_dtype=bf16)` keeps unsharded params/grads in fp32.
  float8       swaps every Linear for torchao's `Float8Linear` (dynamic per-tensor e4m3 scaling,
               the path torchtitan calls `float8`) before FSDP2 wraps the model.
  mxfp8        swaps every Linear for torchao's `MXFP8Linear` (block-scaled e4m3, the path
               torchtitan calls `mxfp8`) before FSDP2 wraps the model.

A mode that raises is not a failure of this script: the question is which layer stops it
(hardware / compiler / framework), and the exact exception -- type, message, and the first
Neuron frame of the traceback -- is the evidence, recorded in the result file whether the mode
ran or raised. Only rank 0 writes the result file; every rank prints its own [MODE] line.

  torchrun --nproc_per_node=4 fsdp2_precision.py --steps 5 --result-file /work/result.json
"""

import argparse
import contextlib
import json
import os
import time
import traceback

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh

MODES = ["bf16", "fp32-master", "float8", "mxfp8", "mxfp8-neuron"]


def log(rank: int, msg: str) -> None:
    print(f"[rank {rank}] {msg}", flush=True)


def build_model(vocab: int, d: int, ff: int, layers: int, heads: int, kv_heads: int, seed: int):
    """A tiny Qwen3-shaped causal LM, random init -- no download, no tokenizer needed."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=d, intermediate_size=ff, num_hidden_layers=layers,
                       num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=d // heads,
                       max_position_embeddings=256, tie_word_embeddings=False)
    return Qwen3ForCausalLM(cfg), cfg


def linear_fqns(model: nn.Module):
    return [name for name, m in model.named_modules() if isinstance(m, nn.Linear)]


def convert_float8(model: nn.Module) -> None:
    """In-place: every eligible `nn.Linear` of the model becomes a torchao `Float8Linear`
    (dynamic e4m3 scaling, `torchtitan`'s plain `float8`). Raises whatever torchao raises on
    a device that cannot run it -- `convert_to_float8_training` itself only filters which
    `nn.Linear` modules qualify (16-byte alignment); it does not check the device."""
    from torchao.float8 import convert_to_float8_training

    convert_to_float8_training(model)


def _swap_linear(module: nn.Module, cls, **kwargs) -> None:
    """Replaces every `nn.Linear` under `module` (recursively) with `cls(in, out, bias=...,
    **kwargs)`, copying the existing weight/bias so the swap changes only the op the forward
    uses, not the values."""
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            new = cls(child.in_features, child.out_features, bias=child.bias is not None, **kwargs)
            new.weight.data.copy_(child.weight.data)
            if child.bias is not None:
                new.bias.data.copy_(child.bias.data)
            setattr(module, name, new.to(child.weight.device, child.weight.dtype))
        else:
            _swap_linear(child, cls, **kwargs)


def convert_mxfp8(model: nn.Module, kernel_preference: str = "AUTO") -> None:
    """In-place: every `nn.Linear` of the model becomes a torchao `MXFP8Linear` (block-scaled
    e4m3, `torchtitan`'s `mxfp8`). `kernel_preference` is `MXFP8Linear`'s own enum: AUTO picks
    the cast kernel the *device* registered (CUDA/Triton defaults when none is), NEURON asks
    explicitly for the Neuron fused NKI/MLIR custom op (`torch.ops.neuron.*`, registered only
    when `torch_neuronx.utils.get_platform_target()` starts with "trn3")."""
    from torchao.prototype.moe_training.mxfp8_linear import MXFP8Linear
    from torchao.quantization.quantize_.common.kernel_preference import KernelPreference

    _swap_linear(model, MXFP8Linear, kernel_preference=KernelPreference[kernel_preference])


def fsdp2_wrap(model: nn.Module, mesh, param_dtype):
    """Shards every decoder layer, then the root, with FSDP2's `fully_shard`."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)
    layers = model.model.layers
    for layer in layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    return model


def one_step(model, opt, ids, labels):
    t0 = time.time()
    out = model(input_ids=ids, labels=labels)
    loss = out.loss
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    before = next(model.parameters()).detach().to_local().float().cpu().clone() if hasattr(
        next(model.parameters()), "to_local") else next(model.parameters()).detach().float().cpu().clone()
    opt.step()
    opt.zero_grad(set_to_none=True)
    after = next(model.parameters()).detach()
    after = after.to_local().float().cpu() if hasattr(after, "to_local") else after.float().cpu()
    moved = (after - before).abs().max().item()
    return {"loss": loss.item(), "grad_norm": float(gn), "max_param_change": moved,
            "step_seconds": round(time.time() - t0, 3)}


def run_mode(mode: str, rank: int, world: int, mesh, dev, a) -> dict:
    """Builds a fresh model, applies `mode`'s precision conversion, wraps it with FSDP2, and
    runs `a.steps` synthetic steps. Returns a dict with `ran: bool`; on failure, `error_type`,
    `error_message`, and `error_frame` (the last traceback line inside a Neuron/torchao/FSDP
    frame, the one that names where it actually stopped, not just the caller in this script)."""
    try:
        model, cfg = build_model(a.vocab, a.d, a.ff, a.layers, a.heads, a.kv_heads, seed=0)
        model = model.to(dev)
        if mode == "float8":
            convert_float8(model)
        elif mode == "mxfp8":
            convert_mxfp8(model, kernel_preference="AUTO")
        elif mode == "mxfp8-neuron":
            convert_mxfp8(model, kernel_preference="NEURON")
        param_dtype = torch.bfloat16
        model = fsdp2_wrap(model, mesh, param_dtype)
        if mode == "fp32-master":
            for p in model.parameters():
                if p.dtype != torch.float32:
                    p.data = p.data.float()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        torch.manual_seed(1234 + rank)
        steps = []
        for step in range(a.steps):
            ids = torch.randint(0, a.vocab, (a.batch, a.seqlen), device=dev)
            labels = ids.clone()
            steps.append(one_step(model, opt, ids, labels))
            log(rank, f"{mode} step {step}: {steps[-1]}")
        dist.barrier()
        return {"ran": True, "steps": steps,
                "gradient_nonzero": all(s["grad_norm"] > 0 for s in steps),
                "weights_moved": all(s["max_param_change"] > 0 for s in steps)}
    except Exception as e:  # noqa: BLE001 -- the exception itself is the evidence for this mode
        tb = traceback.format_exc()
        neuron_frames = [l for l in tb.splitlines() if "site-packages" in l and
                          ("neuron" in l.lower() or "torchao" in l.lower() or "fsdp" in l.lower())]
        log(rank, f"{mode} raised {type(e).__name__}: {e}")
        return {"ran": False, "error_type": type(e).__name__, "error_message": str(e)[:2000],
                "error_frame": neuron_frames[-1].strip() if neuron_frames else "",
                "traceback_tail": "\n".join(tb.splitlines()[-25:])}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modes", default=",".join(MODES), help="comma-separated subset of " + ",".join(MODES))
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--seqlen", type=int, default=64)
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--ff", type=int, default=512)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--kv-heads", type=int, default=1)
    p.add_argument("--result-file", default=os.environ.get("RL_RESULT_FILE", ""))
    a = p.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    # One process per NeuronCore of the chip the device plugin gave this pod (default LNC1: 4
    # physical cores for one `aws.amazon.com/neuron` device). Requesting the whole chip (as this
    # Job does) does not make the device plugin set NEURON_RT_VISIBLE_CORES at all -- it is set
    # only when a pod is given a specific subset of a chip's cores -- so the un-set case means
    # "every core of this exclusively-owned chip is ours", and each rank takes core `LOCAL_RANK`
    # directly. Must be set before torch_neuronx opens the runtime.
    given = os.environ.get("NEURON_RT_VISIBLE_CORES")
    first_core = given.split(",")[0].split("-")[0] if given else "0"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(int(first_core) + local_rank)

    import torch_neuronx  # noqa: F401  (registers the "neuron" device and c10d backend)

    dev = torch.device("neuron")
    backend = torch.distributed.Backend.default_device_backend_map.get("neuron", "gloo")
    dist.init_process_group(backend=backend, rank=rank, world_size=world)
    mesh = init_device_mesh("neuron", (world,))
    log(rank, f"device={dev} backend={backend} world={world} NEURON_RT_VISIBLE_CORES={os.environ['NEURON_RT_VISIBLE_CORES']}")

    results = {}
    for mode in a.modes.split(","):
        log(rank, f"=== mode {mode} ===")
        results[mode] = run_mode(mode, rank, world, mesh, dev, a)
        dist.barrier()

    if rank == 0 and a.result_file:
        out = {"device": str(dev), "backend": backend, "world_size": world, "modes": results,
               "checks": {"device_is_neuron": str(dev).startswith("neuron"),
                          "every_mode_attempted": all(m in results for m in a.modes.split(",")),
                          "bf16_ran": results.get("bf16", {}).get("ran") is True,
                          "bf16_weights_moved": results.get("bf16", {}).get("weights_moved") is True}}
        with open(a.result_file, "w") as f:
            json.dump(out, f)
    dist.barrier()
    dist.destroy_process_group()
    log(rank, "[DONE] fsdp2-precision finished all requested modes")


if __name__ == "__main__":
    main()
