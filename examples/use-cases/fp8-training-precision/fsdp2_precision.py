"""FSDP2 precision smoke test on AWS Trainium2 (trn2): is training BF16-only, or does FP8 run?

Shards a small random-init Qwen3-style model with FSDP2 (`torch.distributed.fsdp.fully_shard`,
the FSDP2 API) over the NeuronCores of one trn2.3xlarge, under `torchrun`, and takes a fixed
number of synthetic steps for each precision mode in turn:

  bf16         baseline: the model is cast to bf16 before `fully_shard`, so the sharded (master)
               storage is bf16 too, not just the FSDP2 compute cast.
  fp32-master  the model is left in its build-time dtype (fp32) before `fully_shard`; the same
               `MixedPrecisionPolicy(param_dtype=bf16)` as `bf16` casts to bf16 for the unsharded
               (all-gathered) compute copy only. `bf16` and `fp32-master` therefore request the
               identical compute dtype and differ only in the sharded master storage dtype; both
               are recorded in `precision_config` (`master_dtype_before_wrap`/`master_dtype_after_wrap`).
               An earlier version of this script left the model in fp32 before `fully_shard` for
               *both* modes (nothing cast `bf16` to bf16 before wrapping), so the two modes ran
               the identical configuration; this is fixed below.
  float8       swaps every Linear for torchao's `Float8Linear` (dynamic per-tensor e4m3 scaling,
               the path torchtitan calls `float8`) before FSDP2 wraps the model.
  mxfp8        swaps every Linear for torchao's `MXFP8Linear` (block-scaled e4m3, the path
               torchtitan calls `mxfp8`) before FSDP2 wraps the model.

A mode that raises is not a failure of this script: the question is which layer stops it
(hardware / compiler / framework), and the exact exception -- type, message, and the first
Neuron frame of the traceback -- is the evidence, recorded in the result file whether the mode
ran or raised. Only rank 0 writes the result file; every rank prints its own [MODE] line.

For a mode that does run, "it ran" is not by itself proof the matmul itself executed in float8
instead of some earlier gate silently upcasting the tensors back to bf16/fp32 before the device
ever sees them. Two independent layers of evidence are captured for step 0 of every mode:

  1. `_Fp8OpCapture`, a `TorchDispatchMode`, records the dtype of every Tensor argument passed
     into any op whose name matches `scaled_mm`/`fp8`/`mx` at the point of dispatch -- PyTorch's
     own op-level view, not what torchao's wrapper classes merely claim.
  2. `torch_neuronx`'s own C++ dispatcher (`torch_neuronx/csrc/core/dispatch/NeuronDispatcher.cpp`,
     `DispatchCore`) optionally logs the StableHLO text AND the dtype of every filtered input /
     exec output tensor for every op it actually sends to the device, gated by the env var
     `TORCH_NEURONX_DISPATCH_DEBUG=1` (set below, before `torch_neuronx` is imported). This is
     compiler/runtime-level evidence from inside the framework that lowers ops onto the chip, not
     just a Python-side observation -- it is what `aten::_scaled_mm`'s dtype actually was when the
     dispatcher itself prepared it for execution. `_capture_dispatch_debug_log` redirects the
     process's real fd 1 (where this C++ logging writes via `std::cout`, which a Python-level
     `sys.stdout` capture would miss) to a temp file for exactly the span of one step's
     forward+backward, then greps it for `_scaled_mm` lines.

`bf16`/`fp32-master` must show zero matches in both layers (the negative control); `float8`/
`mxfp8`/`mxfp8-neuron`, if they run at all, must show float8 dtypes in both. If the dispatcher
never logs a `_scaled_mm` line at all (e.g. this SDK version's build does not compile in that
log statement, or the op never reaches `DispatchCore`), this script records that explicitly --
it does not claim confirmation it could not get.

  torchrun --nproc_per_node=4 fsdp2_precision.py --steps 5 --result-file /work/result.json
"""

import argparse
import contextlib
import json
import os
import re
import sys
import time
import traceback

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.utils._python_dispatch import TorchDispatchMode

MODES = ["bf16", "fp32-master", "float8", "mxfp8", "mxfp8-neuron"]

# Substrings of an aten/custom op's qualified name that indicate it is the kind of op torchao's
# float8/mxfp8 paths actually dispatch to for the matmul itself (as opposed to the surrounding
# cast/scale bookkeeping, which runs in bf16/fp32 either way).
_FP8_OP_HINTS = ("scaled_mm", "_scaled_grouped_mm", "fp8", "mx_fp8", "mxfp8")


class _Fp8OpCapture(TorchDispatchMode):
    """Records, for every op dispatched inside this context, the qualified op name and the
    dtype of every Tensor argument -- but only for ops whose name matches `_FP8_OP_HINTS`.
    This is the evidence that the *tensors actually reaching the device-level matmul* were
    genuinely float8 (or mx-scaled float8), not that some earlier Python-level gate merely
    let the call through before silently upcasting. On a mode with no float8 conversion
    (`bf16`, `fp32-master`) this list must stay empty -- that emptiness is itself the negative
    control proving the capture mechanism isn't a false positive."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = str(func)
        if any(h in name.lower() for h in _FP8_OP_HINTS) and len(self.calls) < 8:
            flat = []
            for x in args:
                if isinstance(x, torch.Tensor):
                    flat.append(str(x.dtype))
            self.calls.append({"op": name, "arg_dtypes": flat})
        return out


_SCALED_MM_LINE = re.compile(r"_scaled_mm")
_FLOAT8_DTYPE_TOKEN = re.compile(r"Float8_e[45]m[23]\w*", re.IGNORECASE)


@contextlib.contextmanager
def _capture_dispatch_debug_log(path: str):
    """Redirects this process's real fd 1 to `path` for the duration of the block, then restores
    it. `torch_neuronx`'s C++ dispatcher writes its `TORCH_NEURONX_DISPATCH_DEBUG` lines via
    `std::cout`, which only an fd-level redirect catches -- `contextlib.redirect_stdout` only
    swaps Python's `sys.stdout` object and would miss them entirely."""
    sys.stdout.flush()
    saved_fd = os.dup(1)
    fh = open(path, "w")
    os.dup2(fh.fileno(), 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved_fd, 1)
        os.close(saved_fd)
        fh.close()


def _extract_scaled_mm_evidence(path: str, max_lines: int = 20) -> dict:
    """Greps a dispatch-debug log for `_scaled_mm` lines (the native fp8 matmul op's own
    dispatch-level log, from `torch_neuronx`'s `DispatchCore`/`LogTensors`/`DowncastArgs`) and
    reports whether any of them names a float8 dtype. Reports explicitly, rather than silently
    returning an empty result, when the file never got any such line at all -- that distinction
    (no matching op vs. the op ran with a dtype we didn't expect) matters for the conclusion."""
    matched = []
    fp8_seen = False
    saw_file = os.path.exists(path)
    if saw_file:
        with open(path, errors="replace") as f:
            for line in f:
                if _SCALED_MM_LINE.search(line):
                    matched.append(line.strip()[:400])
                    if _FLOAT8_DTYPE_TOKEN.search(line):
                        fp8_seen = True
                    if len(matched) >= max_lines:
                        break
    return {"env": "TORCH_NEURONX_DISPATCH_DEBUG=1", "log_file_existed": saw_file,
            "matched_scaled_mm_line_count": len(matched), "sample_lines": matched,
            "a_matched_line_names_a_float8_dtype": fp8_seen}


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


def convert_float8(model: nn.Module) -> dict:
    """In-place: every eligible `nn.Linear` of the model becomes a torchao `Float8Linear`
    (dynamic e4m3 scaling, `torchtitan`'s plain `float8`). Raises whatever torchao raises on
    a device that cannot run it -- `convert_to_float8_training` itself only filters which
    `nn.Linear` modules qualify (16-byte alignment); it does not check the device. Returns the
    `Float8LinearConfig`'s scaling config -- recorded regardless of whether the mode later
    raises, so a `_scaled_mm` rejection names which scale configuration it rejected instead of
    leaving that to be inferred from reading torchao's default (`ScalingGranularity.TENSORWISE`
    for every `CastConfig` unless a `recipe_name` is given, e.g. `"rowwise"`)."""
    from torchao.float8 import convert_to_float8_training
    from torchao.float8.config import Float8LinearConfig

    config = Float8LinearConfig()  # the same default convert_to_float8_training uses when config=None
    convert_to_float8_training(model, config=config)
    return {"scaling_type_input": str(config.cast_config_input.scaling_type),
            "scaling_granularity_input": str(config.cast_config_input.scaling_granularity),
            "scaling_granularity_weight": str(config.cast_config_weight.scaling_granularity),
            "scaling_granularity_grad_output": str(config.cast_config_grad_output.scaling_granularity)}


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


def _local_param_dtype(model: nn.Module) -> str:
    """The sharded (master, persistent) storage dtype of the first parameter -- `.to_local()`
    unwraps the `DTensor` FSDP2's `fully_shard` produces; this is the dtype the `bf16` and
    `fp32-master` modes are supposed to differ on, independent of `MixedPrecisionPolicy.param_dtype`
    (which only names the unsharded, all-gathered compute copy's dtype, not this one)."""
    p = next(model.parameters())
    return str((p.to_local() if hasattr(p, "to_local") else p).dtype)


def one_step(model, opt, ids, labels, capture_fp8_ops: bool = False, dispatch_log_path: str = None):
    t0 = time.time()
    cap = _Fp8OpCapture() if capture_fp8_ops else contextlib.nullcontext()
    fdcap = _capture_dispatch_debug_log(dispatch_log_path) if dispatch_log_path else contextlib.nullcontext()
    with cap, fdcap:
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
    result = {"loss": loss.item(), "grad_norm": float(gn), "max_param_change": moved,
              "step_seconds": round(time.time() - t0, 3)}
    if capture_fp8_ops:
        result["fp8_op_evidence"] = cap.calls
    if dispatch_log_path:
        result["dispatch_debug_evidence"] = _extract_scaled_mm_evidence(dispatch_log_path)
    return result


def run_mode(mode: str, rank: int, world: int, mesh, dev, a) -> dict:
    """Builds a fresh model, applies `mode`'s precision conversion, wraps it with FSDP2, and
    runs `a.steps` synthetic steps. Returns a dict with `ran: bool`; on failure, `error_type`,
    `error_message`, and `error_frame` (the last traceback line inside a Neuron/torchao/FSDP
    frame, the one that names where it actually stopped, not just the caller in this script)."""
    precision_config = None
    try:
        model, cfg = build_model(a.vocab, a.d, a.ff, a.layers, a.heads, a.kv_heads, seed=0)
        model = model.to(dev)
        if mode == "float8":
            precision_config = convert_float8(model)
        elif mode == "mxfp8":
            convert_mxfp8(model, kernel_preference="AUTO")
        elif mode == "mxfp8-neuron":
            convert_mxfp8(model, kernel_preference="NEURON")
        elif mode == "bf16":
            # Cast the master storage to bf16 *before* `fully_shard`: FSDP2's sharded parameter
            # keeps whatever dtype it had at wrap time, and `MixedPrecisionPolicy.param_dtype`
            # below only names the unsharded (all-gathered) compute copy's dtype, not this one.
            # `build_model` returns fp32 parameters (no cast of its own), so without this line
            # "bf16" mode's master storage would stay fp32 -- identical to "fp32-master".
            model = model.to(torch.bfloat16)
        master_dtype_before_wrap = _local_param_dtype(model) if mode in ("bf16", "fp32-master") else None
        param_dtype = torch.bfloat16
        model = fsdp2_wrap(model, mesh, param_dtype)
        if mode in ("bf16", "fp32-master"):
            precision_config = {"master_dtype_before_wrap": master_dtype_before_wrap,
                                 "master_dtype_after_wrap": _local_param_dtype(model),
                                 "mp_param_dtype": str(param_dtype), "mp_reduce_dtype": "torch.float32"}
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        torch.manual_seed(1234 + rank)
        steps = []
        for step in range(a.steps):
            ids = torch.randint(0, a.vocab, (a.batch, a.seqlen), device=dev)
            labels = ids.clone()
            # Only step 0 pays for dispatch capture -- it's the evidence step, not a timing one.
            # Only rank 0's dispatch log is kept (every rank runs the identical op sequence on
            # its own shard, so one rank's log is representative; capturing all 4 would just be
            # four copies of the same evidence).
            dlog = f"/tmp/dispatch-{mode}.log" if (step == 0 and rank == 0) else None
            steps.append(one_step(model, opt, ids, labels, capture_fp8_ops=(step == 0), dispatch_log_path=dlog))
            log(rank, f"{mode} step {step}: {steps[-1]}")
        dist.barrier()
        fp8_ops_seen = steps[0].get("fp8_op_evidence", [])
        return {"ran": True, "steps": steps,
                "gradient_nonzero": all(s["grad_norm"] > 0 for s in steps),
                "weights_moved": all(s["max_param_change"] > 0 for s in steps),
                "fp8_op_evidence": fp8_ops_seen,
                "fp8_op_dispatched": len(fp8_ops_seen) > 0,
                "dispatch_debug_evidence": steps[0].get("dispatch_debug_evidence"),
                "precision_config": precision_config}
    except Exception as e:  # noqa: BLE001 -- the exception itself is the evidence for this mode
        tb = traceback.format_exc()
        neuron_frames = [l for l in tb.splitlines() if l.strip().startswith("File \"") and
                          ("neuron" in l.lower() or "torchao" in l.lower() or "fsdp" in l.lower())]
        log(rank, f"{mode} raised {type(e).__name__}: {e}")
        # precision_config, when set (float8), names the exact scale configuration
        # (scaling_type/scaling_granularity) that was in effect when this mode raised -- e.g.
        # which of "tensorwise"/"rowwise" torch._scaled_mm rejected, not left to be inferred
        # from torchao's source.
        return {"ran": False, "error_type": type(e).__name__, "error_message": str(e)[:2000],
                "precision_config": precision_config,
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
    # One process per NeuronCore of the chip the device plugin gave this pod (default LNC2: 4
    # logical cores for one `aws.amazon.com/neuron` device -- trn2.3xlarge's 8 physical
    # NeuronCores pair up into 4 under LNC2; confirmed with `neuron-ls` and
    # `$NEURON_LOGICAL_NC_CONFIG`, both report `2`, not LNC1, which would give 8). Requesting the
    # whole chip (as this Job does) does not make the device plugin set NEURON_RT_VISIBLE_CORES at all -- it is set
    # only when a pod is given a specific subset of a chip's cores -- so the un-set case means
    # "every core of this exclusively-owned chip is ours", and each rank takes core `LOCAL_RANK`
    # directly. Must be set before torch_neuronx opens the runtime.
    given = os.environ.get("NEURON_RT_VISIBLE_CORES")
    first_core = given.split(",")[0].split("-")[0] if given else "0"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(int(first_core) + local_rank)
    # Turns on torch_neuronx's own C++ dispatcher's per-op debug logging (StableHLO text + the
    # dtype of every filtered input/exec output tensor, via std::cout) -- this is the compiler
    # /runtime-level fp8 evidence `_capture_dispatch_debug_log` later greps out of fd 1. Read
    # once at the C++ logger's static init, so it must be set before `torch_neuronx` is imported
    # and cannot be toggled per-mode afterward; it is cheap enough for this tiny model.
    os.environ.setdefault("TORCH_NEURONX_DISPATCH_DEBUG", "1")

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
        # Negative control: a mode that never converts anything to float8 (bf16, fp32-master)
        # must show zero captured fp8-shaped ops -- if it doesn't, the capture mechanism itself
        # is the thing that's broken, and any "fp8_op_dispatched: true" elsewhere is suspect.
        no_fp8_modes = [m for m in ("bf16", "fp32-master") if results.get(m, {}).get("ran")]
        no_fp8_clean = all(not results[m].get("fp8_op_dispatched") for m in no_fp8_modes)
        fp8_modes = [m for m in ("float8", "mxfp8", "mxfp8-neuron") if results.get(m, {}).get("ran")]

        def dispatch_log(m):
            return (results.get(m, {}) or {}).get("dispatch_debug_evidence") or {}

        dispatch_log_ever_matched = any(dispatch_log(m).get("matched_scaled_mm_line_count", 0) > 0
                                         for m in a.modes.split(","))
        # `checks` holds only run-validity conditions (a false value here means this run is not
        # trustworthy evidence, not that FP8 failed to train -- that is `observations`, below).
        # `any_fp8_mode_ran_and_dispatched_fp8_op`/`dispatch_debug_log_observed_any_scaled_mm_call`/
        # `fp8_modes_dispatch_log_shows_float8_dtype` used to live in `checks`: on `trn2`, where
        # no FP8 mode is expected to dispatch a real FP8 op, that made `passed` false on every
        # correct run of this example, indistinguishable from a broken one. They are
        # observations of what this run found, not conditions the run must meet.
        out = {"device": str(dev), "backend": backend, "world_size": world, "modes": results,
               "checks": {"device_is_neuron": str(dev).startswith("neuron"),
                          "every_mode_attempted": all(m in results for m in a.modes.split(",")),
                          "bf16_ran": results.get("bf16", {}).get("ran") is True,
                          "bf16_weights_moved": results.get("bf16", {}).get("weights_moved") is True,
                          "fp8_dispatch_capture_negative_control_clean": no_fp8_clean},
               # The dispatch-debug-log detector below has a negative control (bf16/fp32-master
               # show zero matched lines) but no positive control in this result: no mode in this
               # example has been shown, on this chip, to make it log a real `_scaled_mm` match.
               # An empty `dispatch_debug_log_observed_any_scaled_mm_call` is therefore evidence
               # that no mode's `_scaled_mm` call was logged, not proof the detector would catch
               # one if it happened.
               "observations": {"any_fp8_mode_ran_and_dispatched_fp8_op": any(
                              results[m].get("fp8_op_dispatched") for m in fp8_modes),
                          "dispatch_debug_log_observed_any_scaled_mm_call": dispatch_log_ever_matched,
                          "dispatch_debug_log_has_positive_control": False,
                          "fp8_modes_dispatch_log_shows_float8_dtype": {
                              m: dispatch_log(m).get("a_matched_line_names_a_float8_dtype", False)
                              for m in fp8_modes}}}
        with open(a.result_file, "w") as f:
            json.dump(out, f)
    dist.barrier()
    dist.destroy_process_group()
    log(rank, "[DONE] fp8-training-precision finished all requested modes")


if __name__ == "__main__":
    main()
