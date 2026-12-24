"""Follow-up to `fsdp2_precision.py`'s `float8` mode: that mode's `NotImplementedError` names the
scale configurations it did *not* try -- "Use float32 tensorwise or rowwise scales, or
float8_e8m0fnu MXFP8 scales" -- because the default `Float8LinearConfig` it used is dynamic
per-tensor (tensorwise) scaling with `torch.float8_e4m3fn`/`torch.float8_e5m2`, whose *scale*
tensors are already float32 and tensorwise; the rejection message names configurations that may
not be what actually differs. This script finds out, on this trn2.3xlarge chip, whether the
configurations the error message names let float8 training run, at three levels:

  1. `probe_scaled_mm()`: calls `torch._scaled_mm` directly (no torchao, no FSDP2) for every
     (operand dtype) x (scale granularity) combination this chip's stock PyTorch float8 dtypes
     and the error message together suggest matter: `float8_e4m3fn` and `float8_e5m2` (the two
     dtypes `fsdp2_precision.py`'s NKI micro-check already confirmed reach a real MATMUL
     instruction at the ISA level -- see `nki_fp8_matmul_check.py`), each with a tensorwise
     (scalar) and a rowwise (per-row) float32 scale. There is no stock PyTorch dtype for
     Trainium's native `nl.float8_e4m3` (max 240); `torch.float8_e4m3fn` is OCP e4m3 (max 448)
     and is the only "e4m3" `torch._scaled_mm` can be called with from Python -- this script
     records that distinction instead of fabricating a dtype that does not exist in `torch`.
  2. `probe_scaled_mm_backward()`: for every combination (1) ran without raising, makes the same
     two operands into float8 leaf tensors with `requires_grad=True` and calls `.sum().backward()`
     on the result, recording whether PyTorch has an autograd formula for `_scaled_mm` at all on
     this build (`float8` training needs a *differentiable* path; torchao's `Float8Linear`
     supplies that with its own custom autograd function, which this raw-op probe does not).
  3. `probe_float8_linear_training()`: runs the actual training entry point, torchao's
     `Float8LinearConfig.from_recipe_name()`, for every recipe this install's
     `Float8LinearRecipeName` lists (`tensorwise` -- `fsdp2_precision.py`'s existing default,
     included as the known-failing baseline; `rowwise`; `rowwise_with_gw_hp`), on a single real
     `nn.Linear` with one real forward+backward+optimizer step (no FSDP2 -- the earlier `float8`
     mode's rejection happens before FSDP2 wraps anything, so FSDP2 is not needed to answer this).

A first real run showed (3) actually runs for every recipe, including the default `tensorwise`
one -- on a bare `nn.Linear`, not wrapped in FSDP2. That raised two new questions this script
also answers directly rather than by inference: `probe_torchao_dtype_translation()` reads
`torchao.float8.config`'s own `e4m3_dtype`/`e5m2_dtype` module globals (the dtype a `CastConfig`
actually resolves to, not what the recipe's name implies) and `probe_float8_linear_op_level_evidence()`
wraps one step in `_Fp8OpCaptureDetailed` to record every dispatched fp8 op's real tensor
dtype/shape/device -- settling whether `Float8Linear` secretly uses a dtype `torch._scaled_mm`
already accepts, and whether every tensor involved is really on the `neuron` device rather than
having silently fallen back to CPU. `probe_fsdp2_vs_no_fsdp2()` then runs the *same* tiny model
and the *same* default config once without FSDP2 and once with it, to find out whether
`fsdp2_precision.py`'s `float8` mode needs FSDP2's wrapping to reproduce its
`NotImplementedError` -- and if it does, records the exact dtype/shape of the call it raised on
(e.g. whether FSDP2's `DTensor` scale is no longer the plain shape the no-FSDP2 case used).
`log_lnc_and_env()` also records `neuron-ls` and `$NEURON_LOGICAL_NC_CONFIG` directly, instead of
trusting a remembered "LNC1 vs LNC2" claim.

A later follow-up added to `probe_fsdp2_vs_no_fsdp2()` itself: `probe_scaled_mm()` above and the
SDK 2.34.0 release notes both show `torch._scaled_mm(float8_e5m2, ...)` reaches a real forward on
this chip (unlike `float8_e4m3fn`, rejected under every scale granularity). That function now
also builds a `Float8LinearConfig` whose `cast_config_input`/`cast_config_weight`/
`cast_config_grad_output` all target `torch.float8_e5m2` explicitly, and runs one real training
step of the genuinely-converted `nn.Sequential` model with it: without FSDP2, without FSDP2 with
the CPU-fallback mechanism blocked, and with FSDP2 -- see that function's own docstring for the
full detail and why all cases must share one `torch.distributed` process group.

If any of the first three makes a real float8 matmul execute, phase 2 (`--capture-only`, same split as
`nki_fp8_matmul_check.py` and for the same reason: the process that runs the matmul holds every
NeuronCore until it exits) profiles that one step and reads its `Instruction` table for the
executed MATMUL's `src1_dtype`/`src2_dtype` -- the same evidence this example's NKI check uses --
so a config that "ran" is confirmed to have actually computed in float8 on this chip's Tensor
Engine, not silently upcast. Only the first config that ran is profiled (one instruction-level
check is enough to answer "does this actually reach the Tensor Engine in float8").

  python3 scale_config_probe.py --result-file /work/scale-probe.json \\
      --profile-root /work/scale-probe-profile --capture-plan /work/scale-probe-profile/plan.json
  python3 scale_config_probe.py --result-file /work/scale-probe.json --capture-only \\
      --capture-plan /work/scale-probe-profile/plan.json
"""

import argparse
import json
import os
import subprocess
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nki_fp8_matmul_check import newest_neffs, profile_matmul_instruction_dtype  # noqa: E402

MODE_TAG = "scale-config-probe"
_FP8_OP_HINTS = ("scaled_mm", "_scaled_grouped_mm", "fp8", "mx_fp8", "mxfp8",
                  # Also capture the real matmul ops themselves, not just fp8/scaled_mm-named
                  # ones -- a real run showed a case can run `abs`/`max`/`clamp`/`reciprocal`/
                  # `mul` (real quantization) and then still multiply on `aten.mm.default` with
                  # plain bf16 operands, never on the fp8-cast tensors those ops just produced.
                  # Without these, that case's capture would be empty and look like "no evidence
                  # either way" instead of the direct proof that it is.
                  "mm.default", "addmm", ".linear.default")


def log(msg: str) -> None:
    print(f"[{MODE_TAG}] {msg}", flush=True)


def describe_float8_tensor(t) -> dict:
    """The outer tensor's own `type()`/`.dtype`, plus -- if `t` is a torchao tensor subclass that
    wraps a lower-precision tensor (`Float8Tensor`-family classes typically hold the real cast
    data under `_data` and the scale under `_scale`) -- the *inner* wrapped tensor's dtype too.
    A tensor subclass's outer `.dtype` reports the subclass's logical (often high-precision)
    dtype by design; checking only the outer `.dtype` of a call's arguments, as a `TorchDispatchMode`
    capture does, cannot by itself tell whether the data underneath is really float8. This
    answers the review question of whether an observed `torch.bfloat16` on `aten.mm`/`addmm`
    was the outer dtype of a wrapped float8 tensor (not float8 at all, then) or a genuinely
    unwrapped bf16 tensor -- by unwrapping `t` directly with `getattr`, not just reading dispatch
    args."""
    info = {"outer_type": type(t).__name__, "outer_dtype": str(getattr(t, "dtype", None))}
    for attr in ("_data", "_tensor", "_elem", "_local_tensor"):
        inner = getattr(t, attr, None)
        if inner is not None and hasattr(inner, "dtype") and inner is not t:
            info[f"{attr}_type"] = type(inner).__name__
            info[f"{attr}_dtype"] = str(inner.dtype)
            grandchild = getattr(inner, "_data", None)
            if grandchild is not None and hasattr(grandchild, "dtype") and grandchild is not inner:
                info[f"{attr}__data_type"] = type(grandchild).__name__
                info[f"{attr}__data_dtype"] = str(grandchild.dtype)
    scale = getattr(t, "_scale", None)
    if scale is not None and hasattr(scale, "dtype"):
        info["_scale_dtype"] = str(scale.dtype)
        info["_scale_shape"] = list(scale.shape)
    return info


def scaled_mm_calls_in(cap) -> list:
    """The subset of `_Fp8OpCaptureDetailed.calls` whose op name contains `scaled_mm` --
    answers "did `aten._scaled_mm` (or `_scaled_mm_v2`) actually get dispatched for this step",
    directly, instead of inferring it from what `aten.mm`/`addmm`/`linear` received. `calls` is
    already filtered by `_FP8_OP_HINTS`, which includes `"scaled_mm"`, so this does not need a
    second capture pass."""
    return [c for c in cap.calls if "scaled_mm" in c["op"].lower()]


class _Fp8OpCaptureDetailed:
    """Like `fsdp2_precision.py`'s `_Fp8OpCapture`, but records each Tensor arg's `shape` and
    `device` as well as `dtype` -- needed to test whether a call that raises did so with a scale
    tensor whose shape/dtype differs from what the no-FSDP2 case used (e.g. a DTensor-wrapped
    scale that is no longer the plain 0-d/`(M,1)` shape the standalone case produces). Records
    the call's args *before* invoking the real op, not after, so a call that raises is still
    captured with its real argument shapes/dtypes/devices -- the exact evidence requested for
    "which call stopped, with what shape/dtype"."""

    def __init__(self):
        self.calls = []
        # Every dispatched op's bare name, unfiltered, capped -- if `calls` (the fp8-hint-
        # filtered list) stays empty while a step clearly executes (no exception, output on the
        # right device), this is what shows whether `_scaled_mm`/any fp8-named op was dispatched
        # at all, or whether Float8Linear's forward silently took a different, non-fp8 path on
        # this platform (e.g. a plain high-precision matmul) instead of raising or truly casting.
        self.all_ops = []

    def __enter__(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        outer = self

        class _Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                import torch

                kwargs = kwargs or {}
                name = str(func)
                if len(outer.all_ops) < 200:
                    outer.all_ops.append(name)
                if any(h in name.lower() for h in _FP8_OP_HINTS) and len(outer.calls) < 40:
                    flat = []
                    for x in args:
                        if isinstance(x, torch.Tensor):
                            entry = {"dtype": str(x.dtype), "shape": list(x.shape), "device": str(x.device),
                                      "type": type(x).__name__}
                            # The outer `.dtype` above is exactly what a tensor subclass can
                            # misreport (R1's "Check the real argument dtype" point): a
                            # `Float8TrainingTensor`-typed arg can still say `torch.bfloat16`
                            # here while the data it wraps is a different precision. Any arg
                            # whose `type()` is not plain `Tensor`/`Parameter` is unwrapped with
                            # the same `describe_float8_tensor()` used on the weight, so this
                            # capture answers the inner-dtype question for the exact tensor that
                            # was actually dispatched to the op, not just the module's weight.
                            if type(x).__name__ not in ("Tensor", "Parameter"):
                                entry["inner"] = describe_float8_tensor(x)
                            flat.append(entry)
                    outer.calls.append({"op": name, "args": flat})
                return func(*args, **kwargs)

        self._mode = _Mode()
        self._mode.__enter__()
        return self

    def __exit__(self, *exc):
        return self._mode.__exit__(*exc)


def _summarize_ops(all_ops: list) -> dict:
    """Op name -> dispatch count, for `_Fp8OpCaptureDetailed.all_ops` -- compact enough for the
    result JSON while still showing exactly which ops (fp8-named or not) a step dispatched."""
    from collections import Counter

    return dict(Counter(all_ops))


def log_lnc_and_env() -> dict:
    """`neuron-ls` + the real `NEURON_LOGICAL_NC_CONFIG` env var on this pod -- trn2.3xlarge's 8
    physical NeuronCores pair up into 4 logical ones under the default LNC2 (LNC1 would give 8);
    the README/PR previously mislabeled this LNC1. Cheap, run once."""
    try:
        ls = subprocess.run(["neuron-ls"], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:  # noqa: BLE001
        ls = f"neuron-ls failed: {type(e).__name__}: {e}"
    return {"neuron_ls": ls, "NEURON_LOGICAL_NC_CONFIG": os.environ.get("NEURON_LOGICAL_NC_CONFIG")}


def probe_torchao_dtype_translation() -> dict:
    """Answers "why did `Float8Linear`'s default (nominally e4m3) recipe run when raw
    `torch._scaled_mm(float8_e4m3fn, ...)` was rejected?" by reading `torchao.float8.config`'s
    own module-level `e4m3_dtype`/`e5m2_dtype` -- the dtype `Float8LinearConfig`'s `__post_init__`
    actually assigns to a `CastConfig` whose `target_dtype` was left `None` -- directly, instead
    of assuming it is `torch.float8_e4m3fn` just because the name says "e4m3". If this installed
    `torchao-neuron` fork remaps `e4m3_dtype` to something `torch._scaled_mm` already accepts
    (e.g. `torch.float8_e5m2`) on this platform, that alone would explain the discrepancy."""
    from torchao.float8 import config as ao_config

    return {"e4m3_dtype": str(ao_config.e4m3_dtype), "e5m2_dtype": str(ao_config.e5m2_dtype)}


def probe_float8_linear_op_level_evidence() -> dict:
    """Runs the default ("tensorwise") recipe's `Float8Linear` one real step wrapped in
    `_Fp8OpCaptureDetailed`, and checks every parameter/activation's own `.device` -- direct
    evidence of (a) whether the tensors that reach the dispatched fp8 op are actually on the
    `neuron` device rather than having silently fallen back to CPU, and (b) what dtype the op
    actually received, independent of what the recipe's name or `target_dtype` claims."""
    import torch
    import torch.nn as nn
    from torchao.float8 import convert_to_float8_training
    from torchao.float8.config import Float8LinearConfig

    dev = torch.device("neuron")
    entry = {"ran": False}
    try:
        model = nn.Linear(32, 32, bias=False).to(dev, torch.bfloat16)
        convert_to_float8_training(model, config=Float8LinearConfig())  # the "tensorwise" default
        entry["param_devices"] = [str(p.device) for p in model.parameters()]
        entry["param_types"] = [type(p).__name__ for p in model.parameters()]
        # Outer type()/.dtype and, if the weight is a torchao tensor subclass wrapping a
        # lower-precision tensor, the inner wrapped tensor's own dtype too (not just the outer
        # one a dispatch capture would see) -- see describe_float8_tensor's docstring.
        entry["weight_descriptor"] = describe_float8_tensor(next(model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        x = torch.randn(8, 32, device=dev, dtype=torch.bfloat16)
        entry["input_device"] = str(x.device)
        cap = _Fp8OpCaptureDetailed()
        with cap:
            out = model(x)
            entry["output_device"] = str(out.device)
            loss = out.sum()
            loss.backward()
        opt.step()
        entry["ran"] = True
        entry["fp8_op_calls"] = cap.calls
        entry["scaled_mm_calls"] = scaled_mm_calls_in(cap)
        entry["scaled_mm_dispatched"] = len(entry["scaled_mm_calls"]) > 0
        entry["all_ops"] = _summarize_ops(cap.all_ops)
        # Re-check the weight descriptor after the step too: `convert_to_float8_training` may
        # only replace the weight with a float8 tensor subclass lazily, at the first forward.
        entry["weight_descriptor_after_step"] = describe_float8_tensor(next(model.parameters()))
    except Exception as e:  # noqa: BLE001
        entry["error_type"] = type(e).__name__
        entry["error_message"] = str(e)[:2000]
        entry["fp8_op_calls"] = cap.calls if "cap" in dir() else []
        entry["scaled_mm_calls"] = scaled_mm_calls_in(cap) if "cap" in dir() else []
        entry["scaled_mm_dispatched"] = len(entry["scaled_mm_calls"]) > 0
        entry["all_ops"] = _summarize_ops(cap.all_ops) if "cap" in dir() else {}
    log(f"float8_linear op-level evidence: ran={entry['ran']} "
        f"param_devices={entry.get('param_devices')} weight_descriptor={entry.get('weight_descriptor')} "
        f"scaled_mm_dispatched={entry.get('scaled_mm_dispatched')} all_ops={entry.get('all_ops')}")
    return entry


def locate_fallback_mechanism_source() -> dict:
    """Greps the installed `torch_neuronx` package for the CPU-fallback mechanism a document
    investigation (`~/tmp/geniac-trn2/fp8docs/FINDINGS.md`) found cited in this package's own
    source: unsupported ops fall back to CPU by default, and
    `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1` blocks that fallback (raising instead).
    Confirms the mechanism exists in *this* install, not just in the upstream repo the
    investigation read."""
    try:
        import torch_neuronx

        pkg_dir = os.path.dirname(torch_neuronx.__file__)
        hits = subprocess.run(
            ["grep", "-rl", "-e", "cpu_fallback", "-e", "FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", pkg_dir],
            capture_output=True, text=True, timeout=60,
        ).stdout.strip().splitlines()
        return {"package_dir": pkg_dir, "files": hits}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def probe_cpu_fallback_check(neff_dir: str = None) -> dict:
    """Tests the leading hypothesis for why the bare `nn.Linear` + default (`tensorwise`)
    `Float8LinearConfig` step "ran" at all: torch-neuronx falls unsupported ops back to CPU by
    default (`torch/reference/best-practices-pytorch-neuron.html`), and a source comment in
    `aten_xfails_registry.py` names this exact op+dtype combination ("The op declines it and
    needs a CPU fallback") -- so "ran" may mean "ran on the CPU", not "ran on the Tensor Engine".
    `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1` blocks that fallback and raises instead.
    Runs the identical step twice -- once with that env var unset (default, fallback allowed)
    and once set to "1" (fallback blocked) -- each time twice more internally (warmup + the
    execution actually profiled, same NEFF-capture pattern as `probe_float8_linear_training`),
    capturing every dispatched fp8 op's real tensor dtype/shape/**device** via
    `_Fp8OpCaptureDetailed`. If blocking the fallback turns the default run's silent success into
    the same `NotImplementedError` the raw `torch._scaled_mm(float8_e4m3fn, ...)` probe already
    showed, the default run's success was indeed a CPU fallback. If the blocked run still
    succeeds, the op genuinely ran on the Tensor Engine without needing CPU rescue."""
    import torch
    import torch.nn as nn
    from torchao.float8 import convert_to_float8_training
    from torchao.float8.config import Float8LinearConfig

    dev = torch.device("neuron")

    def one_run(block_fallback: bool) -> dict:
        prior = os.environ.get("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS")
        if block_fallback:
            os.environ["TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS"] = "1"
        else:
            os.environ.pop("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", None)
        entry = {"block_fallback": block_fallback, "ran": False, "neff_path": None}
        cap = _Fp8OpCaptureDetailed()
        try:
            torch.manual_seed(0)
            model = nn.Linear(32, 32, bias=False).to(dev, torch.bfloat16)
            convert_to_float8_training(model, config=Float8LinearConfig())
            opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
            x = torch.randn(8, 32, device=dev, dtype=torch.bfloat16)

            def one_step():
                with cap:
                    out = model(x)
                    out_device = str(out.device)
                    loss = out.sum()
                    loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                return out_device

            one_step()  # warmup; discarded (its fp8_op_calls still land in cap, that is fine)
            neffs_before = newest_neffs(neff_dir) if neff_dir else set()
            out_device = one_step()
            if neff_dir:
                new_neffs = newest_neffs(neff_dir) - neffs_before
                entry["neff_path"] = max(new_neffs, key=os.path.getmtime) if new_neffs else None
            entry["ran"] = True
            entry["output_device"] = out_device
            entry["param_device_after"] = str(next(model.parameters()).device)
        except Exception as e:  # noqa: BLE001
            entry["error_type"] = type(e).__name__
            entry["error_message"] = str(e)[:2000]
        entry["fp8_op_calls"] = cap.calls
        entry["all_ops"] = _summarize_ops(cap.all_ops)
        if prior is None:
            os.environ.pop("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", None)
        else:
            os.environ["TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS"] = prior
        log(f"cpu_fallback_check block_fallback={block_fallback}: ran={entry['ran']} "
            f"error={entry.get('error_type')} output_device={entry.get('output_device')} "
            f"neff_path={entry['neff_path']} fp8_op_call_devices="
            f"{[[a['device'] for a in c['args']] for c in cap.calls]} all_ops={entry.get('all_ops')}")
        return entry

    return {"default_fallback_allowed": one_run(False), "fallback_blocked": one_run(True)}


def probe_fsdp2_vs_no_fsdp2(neff_dir: str = None) -> dict:
    """The same tiny model (`nn.Sequential` of two real `nn.Linear(64, 64)` -- genuinely has
    child modules for `convert_to_float8_training` to replace, unlike a bare `nn.Linear`), run
    once *without* FSDP2 and once *with* FSDP2's `fully_shard`, under the default (`tensorwise`,
    nominally e4m3) `Float8LinearConfig` -- isolating whether `float8` training's
    `NotImplementedError` in `fsdp2_precision.py` needs FSDP2's wrapping to reproduce, or happens
    regardless of it. Both cases run under `_Fp8OpCaptureDetailed` so a case that raises still
    has the exact dtype/shape/device of the `_scaled_mm` (or related fp8 op) call it raised on.

    Also tries the one remaining escape hatch main asked about after the above was settled: the
    SDK 2.34.0 release notes and this script's own `probe_scaled_mm()` both show
    `torch._scaled_mm` accepts a real forward call for `float8_e5m2` operands with `float32`
    scales on this chip (unlike `float8_e4m3fn`, rejected under every scale granularity tried).
    `make_e5m2_full_config()` builds a `Float8LinearConfig` whose `cast_config_input`/
    `cast_config_weight`/`cast_config_grad_output` *all* target `torch.float8_e5m2` (still
    `DYNAMIC`/`TENSORWISE`, torchao's defaults for everything except `target_dtype`) -- not just
    the default recipe's nominal e4m3, which `probe_torchao_dtype_translation()` already confirms
    resolves to literal `torch.float8_e4m3fn`. Three more cases use this config: no FSDP2, no
    FSDP2 with `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1` (does blocking the
    CPU-fallback mechanism change anything for this config specifically), and with FSDP2. Each
    records whether `_scaled_mm` was actually dispatched with `float8_e5m2`-dtyped tensors
    (`_Fp8OpCaptureDetailed.calls`, not just "did not raise"), and -- if `neff_dir` is given and
    the case ran -- the newest NEFF it compiled, for phase 2 to check the compiled MATMUL
    instruction's own `src1_dtype`/`src2_dtype` (expecting `fp8e5` if this genuinely reaches the
    Tensor Engine in float8).

    A single real `torch.distributed` process group of world size 1 is created once, up front,
    for all five cases to share one `fully_shard`-capable `DeviceMesh` -- this does not need
    `torchrun`; `fsdp2_precision.py`'s own FSDP2 run uses world size 4 for the same reason. All
    five cases must run inside this one process group: `torch_neuronx`'s distributed backend
    asserts the Neuron runtime is not yet initialized when `dist.init_process_group` runs, so a
    second `init_process_group`/`destroy_process_group` pair after device tensors already
    initialized the runtime would hit that assertion again -- this function (unlike an earlier,
    narrower version) never destroys and re-creates the group between cases."""
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torchao.float8 import convert_to_float8_training
    from torchao.float8.config import CastConfig, Float8LinearConfig, ScalingGranularity, ScalingType

    dev = torch.device("neuron")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29599")
    backend = torch.distributed.Backend.default_device_backend_map.get("neuron", "gloo")
    dist.init_process_group(backend=backend, rank=0, world_size=1)
    mesh = init_device_mesh("neuron", (1,))

    def make_default_config():
        return Float8LinearConfig()

    def make_e5m2_full_config():
        cc = CastConfig(scaling_type=ScalingType.DYNAMIC, scaling_granularity=ScalingGranularity.TENSORWISE,
                         target_dtype=torch.float8_e5m2)
        return Float8LinearConfig(cast_config_input=cc, cast_config_weight=cc, cast_config_grad_output=cc)

    def one_case(use_fsdp2: bool, config_builder, block_fallback: bool = False) -> dict:
        prior = os.environ.get("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS")
        if block_fallback:
            os.environ["TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS"] = "1"
        else:
            os.environ.pop("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", None)
        entry = {"use_fsdp2": use_fsdp2, "block_fallback": block_fallback, "ran": False, "neff_path": None}
        cap = _Fp8OpCaptureDetailed()
        try:
            torch.manual_seed(0)
            layers = [nn.Linear(64, 64, bias=False) for _ in range(2)]
            model = nn.Sequential(*layers).to(dev, torch.bfloat16)
            convert_to_float8_training(model, config=config_builder())
            if use_fsdp2:
                mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
                for layer in layers:
                    fully_shard(layer, mesh=mesh, mp_policy=mp)
                fully_shard(model, mesh=mesh, mp_policy=mp)
            p0 = next(model.parameters())
            entry["param_device"] = str(p0.device)
            entry["param_type"] = type(p0).__name__  # DTensor under FSDP2, plain Tensor otherwise
            # The weight descriptor before any step: `convert_to_float8_training` may only
            # actually produce a float8 tensor subclass lazily, at the first forward, so a local
            # unwrap (`to_local()` under FSDP2) of the raw module weight here is expected to show
            # the outer type unchanged from a plain Tensor/DTensor, not yet a Float8 subclass.
            w0 = layers[0].weight
            entry["weight_descriptor_before_step"] = describe_float8_tensor(
                w0.to_local() if hasattr(w0, "to_local") else w0)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
            x = torch.randn(8, 64, device=dev, dtype=torch.bfloat16)

            def one_step():
                with cap:
                    out = model(x)
                    loss = out.sum()
                    loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                return gn

            one_step()  # warmup; discarded (its fp8_op_calls still land in cap, that is fine)
            neffs_before = newest_neffs(neff_dir) if neff_dir else set()
            gn = one_step()
            if neff_dir:
                new_neffs = newest_neffs(neff_dir) - neffs_before
                entry["neff_path"] = max(new_neffs, key=os.path.getmtime) if new_neffs else None
            entry["ran"] = True
            entry["grad_norm"] = float(gn)
            w1 = layers[0].weight
            entry["weight_descriptor_after_step"] = describe_float8_tensor(
                w1.to_local() if hasattr(w1, "to_local") else w1)
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc()
            neuron_frames = [l for l in tb.splitlines() if l.strip().startswith("File \"") and
                              ("neuron" in l.lower() or "torchao" in l.lower() or "fsdp" in l.lower())]
            entry["error_type"] = type(e).__name__
            entry["error_message"] = str(e)[:2000]
            entry["error_frame"] = neuron_frames[-1].strip() if neuron_frames else ""
        entry["fp8_op_calls"] = cap.calls
        entry["scaled_mm_calls"] = scaled_mm_calls_in(cap)
        entry["scaled_mm_dispatched"] = len(entry["scaled_mm_calls"]) > 0
        entry["all_ops"] = _summarize_ops(cap.all_ops)
        if prior is None:
            os.environ.pop("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", None)
        else:
            os.environ["TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS"] = prior
        log(f"fsdp2={use_fsdp2} block_fallback={block_fallback} config={config_builder.__name__}: "
            f"ran={entry['ran']} error={entry.get('error_type')} neff_path={entry['neff_path']} "
            f"scaled_mm_dispatched={entry['scaled_mm_dispatched']} "
            f"weight_after={entry.get('weight_descriptor_after_step')} "
            f"fp8_op_call_dtypes={[[a['dtype'] for a in c['args']] for c in cap.calls]}")
        return entry

    out = {
        "no_fsdp2": one_case(False, make_default_config),
        "with_fsdp2": one_case(True, make_default_config),
        "no_fsdp2_e5m2_full": one_case(False, make_e5m2_full_config),
        "no_fsdp2_e5m2_full_fallback_blocked": one_case(False, make_e5m2_full_config, block_fallback=True),
        "with_fsdp2_e5m2_full": one_case(True, make_e5m2_full_config),
    }
    dist.destroy_process_group()
    return out


def locate_scaled_mm_rejection_source() -> dict:
    """Greps the installed `torch_neuronx` package for the function that raises the
    `NotImplementedError` `fsdp2_precision.py`'s `float8` mode records, so the README/PR can cite
    the real file instead of a remembered path. Cheap (a few hundred files), run once."""
    try:
        import torch_neuronx

        pkg_dir = os.path.dirname(torch_neuronx.__file__)
        hits = subprocess.run(
            ["grep", "-rl", "-e", "tensorwise_rowwise_declined",
             "-e", "torch._scaled_mm on Neuron does not support", pkg_dir],
            capture_output=True, text=True, timeout=60,
        ).stdout.strip().splitlines()
        return {"package_dir": pkg_dir, "files": hits}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def probe_scaled_mm() -> list:
    import torch

    dev = torch.device("neuron")
    M, K, N = 32, 32, 32
    results = []
    # torch.float8_e4m3 (no "fn") does not exist in this torch build (confirmed by
    # `_dump_sources.py`'s `dir(torch)` listing on this real pod: only the "fn"/"fnuz"/e5m2
    # variants and `float8_e8m0fnu` are registered) -- there is no stock-PyTorch equivalent of
    # Trainium's native `nl.float8_e4m3` to pass into `torch._scaled_mm` from Python.
    for dtype_name in ("float8_e4m3fn", "float8_e5m2"):
        dtype = getattr(torch, dtype_name)
        for granularity in ("tensorwise", "rowwise"):
            entry = {"dtype": dtype_name, "granularity": granularity, "ran": False}
            try:
                a_hi = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
                b_hi = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
                a_lo = a_hi.to(dtype)
                b_lo = b_hi.to(dtype)
                if granularity == "tensorwise":
                    scale_a = torch.tensor(1.0, device=dev, dtype=torch.float32)
                    scale_b = torch.tensor(1.0, device=dev, dtype=torch.float32)
                else:
                    scale_a = torch.ones(M, 1, device=dev, dtype=torch.float32)
                    scale_b = torch.ones(1, N, device=dev, dtype=torch.float32)
                out = torch._scaled_mm(a_lo, b_lo, scale_a, scale_b, out_dtype=torch.bfloat16)
                out_cpu = out.detach().cpu()
                entry["ran"] = True
                entry["out_shape"] = list(out_cpu.shape)
                entry["out_has_nan_or_inf"] = bool(torch.isnan(out_cpu).any() or torch.isinf(out_cpu).any())
                log(f"scaled_mm dtype={dtype_name} granularity={granularity}: ran, out shape={entry['out_shape']}")
            except Exception as e:  # noqa: BLE001
                entry["error_type"] = type(e).__name__
                entry["error_message"] = str(e)[:2000]
                log(f"scaled_mm dtype={dtype_name} granularity={granularity}: raised {type(e).__name__}: {e}")
            results.append(entry)
    return results


def probe_scaled_mm_backward(forward_results: list) -> list:
    import torch

    dev = torch.device("neuron")
    M, K, N = 32, 32, 32
    ran_combos = [r for r in forward_results if r.get("ran")]
    if not ran_combos:
        return [{"skipped": "no (dtype, granularity) combination in probe_scaled_mm ran forward"}]
    out = []
    for r in ran_combos:
        dtype = getattr(torch, r["dtype"])
        granularity = r["granularity"]
        entry = {"dtype": r["dtype"], "granularity": granularity, "ran": False}
        try:
            a_lo = torch.randn(M, K, device=dev, dtype=torch.bfloat16).to(dtype).detach().requires_grad_(True)
            b_lo = torch.randn(K, N, device=dev, dtype=torch.bfloat16).to(dtype).detach().requires_grad_(True)
            if granularity == "tensorwise":
                scale_a = torch.tensor(1.0, device=dev, dtype=torch.float32)
                scale_b = torch.tensor(1.0, device=dev, dtype=torch.float32)
            else:
                scale_a = torch.ones(M, 1, device=dev, dtype=torch.float32)
                scale_b = torch.ones(1, N, device=dev, dtype=torch.float32)
            out_t = torch._scaled_mm(a_lo, b_lo, scale_a, scale_b, out_dtype=torch.bfloat16)
            out_t.sum().backward()
            grad_a = a_lo.grad
            entry["ran"] = True
            entry["grad_a_is_none"] = grad_a is None
            entry["grad_a_nonzero"] = bool(grad_a is not None and grad_a.detach().cpu().float().abs().sum() > 0)
            log(f"scaled_mm backward dtype={r['dtype']} granularity={granularity}: ran, "
                f"grad_a_is_none={entry['grad_a_is_none']}")
        except Exception as e:  # noqa: BLE001
            entry["error_type"] = type(e).__name__
            entry["error_message"] = str(e)[:2000]
            log(f"scaled_mm backward dtype={r['dtype']} granularity={granularity}: raised {type(e).__name__}: {e}")
        out.append(entry)
    return out


def probe_float8_linear_training(neff_dir: str = None) -> list:
    """Runs one real forward+backward+optimizer step per recipe, twice (discarding the first --
    matching `nki_fp8_matmul_check.py`'s own "profile the 2nd execution, not the 1st" fix,
    needed because this SDK's `neuron-explorer` returns an empty table for a 1st/warmup
    execution). If `neff_dir` is given, snapshots `newest_neffs` immediately around the 2nd
    (profiled) step of each recipe and records that recipe's own new NEFF path directly --
    the same per-step capture-plan pattern `nki_fp8_matmul_check.py` uses, done inline instead of
    a separate re-run, since torch_neuronx's compile cache means re-running the same tiny model
    later would reuse the already-compiled NEFF and produce no new file to find."""
    import torch
    import torch.nn as nn
    from torchao.float8 import convert_to_float8_training
    from torchao.float8.config import Float8LinearConfig, Float8LinearRecipeName

    dev = torch.device("neuron")
    results = []
    for recipe in Float8LinearRecipeName:
        entry = {"recipe": recipe.value, "ran": False, "neff_path": None}
        try:
            config = Float8LinearConfig.from_recipe_name(recipe)
            entry["cast_config_input"] = {
                "scaling_type": str(config.cast_config_input.scaling_type),
                "scaling_granularity": str(config.cast_config_input.scaling_granularity),
                "target_dtype": str(config.cast_config_input.target_dtype),
            }
            model = nn.Linear(32, 32, bias=False).to(dev, torch.bfloat16)
            convert_to_float8_training(model, config=config)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
            x = torch.randn(8, 32, device=dev, dtype=torch.bfloat16)
            before = next(model.parameters()).detach().float().cpu().clone()

            def one_step():
                out = model(x)
                loss = out.sum()
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                return loss, gn

            one_step()  # warmup; discarded
            neffs_before = newest_neffs(neff_dir) if neff_dir else set()
            loss, gn = one_step()
            if neff_dir:
                new_neffs = newest_neffs(neff_dir) - neffs_before
                entry["neff_path"] = max(new_neffs, key=os.path.getmtime) if new_neffs else None

            after = next(model.parameters()).detach().float().cpu()
            moved = (after - before).abs().max().item()
            gn = float(gn)
            entry["ran"] = True
            entry["loss"] = float(loss.item())
            entry["grad_norm"] = gn
            entry["max_param_change"] = moved
            entry["gradient_nonzero"] = gn > 0
            entry["weights_moved"] = moved > 0
            log(f"Float8Linear recipe={recipe.value}: ran, loss={loss.item()}, grad_norm={gn}, "
                f"max_param_change={moved}, neff_path={entry['neff_path']}")
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc()
            neuron_frames = [l for l in tb.splitlines() if l.strip().startswith("File \"") and
                              ("neuron" in l.lower() or "torchao" in l.lower())]
            entry["error_type"] = type(e).__name__
            entry["error_message"] = str(e)[:2000]
            entry["error_frame"] = neuron_frames[-1].strip() if neuron_frames else ""
            log(f"Float8Linear recipe={recipe.value}: raised {type(e).__name__}: {e}")
        results.append(entry)
    return results


def run_capture_candidate(dev, config, neff_dir: str):
    """Re-runs the one chosen successful config's single step a second time (matching
    `nki_fp8_matmul_check.py`'s own "profile the 2nd execution, not the 1st" fix), snapshotting
    `newest_neffs` immediately before and after so the new NEFF can be identified for phase 2 to
    capture. `config` is either `("float8_linear", recipe_value)` or `("scaled_mm", dtype_name,
    granularity)`."""
    import torch
    import torch.nn as nn

    neffs_before = newest_neffs(neff_dir)
    if config[0] == "float8_linear":
        from torchao.float8 import convert_to_float8_training
        from torchao.float8.config import Float8LinearConfig

        recipe_value = config[1]
        model = nn.Linear(32, 32, bias=False).to(dev, torch.bfloat16)
        convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name(recipe_value))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        x = torch.randn(8, 32, device=dev, dtype=torch.bfloat16)
        for _ in range(2):  # warmup + the execution we profile, same as nki_fp8_matmul_check.py
            out = model(x)
            out.sum().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
    else:
        _, dtype_name, granularity = config
        dtype = getattr(torch, dtype_name)
        M, K, N = 32, 32, 32
        for _ in range(2):
            a_lo = torch.randn(M, K, device=dev, dtype=torch.bfloat16).to(dtype)
            b_lo = torch.randn(K, N, device=dev, dtype=torch.bfloat16).to(dtype)
            if granularity == "tensorwise":
                scale_a = torch.tensor(1.0, device=dev, dtype=torch.float32)
                scale_b = torch.tensor(1.0, device=dev, dtype=torch.float32)
            else:
                scale_a = torch.ones(M, 1, device=dev, dtype=torch.float32)
                scale_b = torch.ones(1, N, device=dev, dtype=torch.float32)
            torch._scaled_mm(a_lo, b_lo, scale_a, scale_b, out_dtype=torch.bfloat16)
    new_neffs = newest_neffs(neff_dir) - neffs_before
    return max(new_neffs, key=os.path.getmtime) if new_neffs else None


def run_probe_phase1(a) -> None:
    os.environ["NEURON_RT_VISIBLE_CORES"] = os.environ.get("NEURON_RT_VISIBLE_CORES", "0")
    # Must be set before torch_neuronx is imported / before any op runs: the native runtime
    # reads NEURON_RT_INSPECT_OUTPUT_DIR once, at this process's first initialization, and
    # ignores every later re-assignment (the same caveat nki_fp8_matmul_check.py's module
    # docstring documents for its own NEFF capture). Setting it only right before the capture
    # step -- which an earlier version of this script did -- meant the runtime had already
    # initialized without it, so no NEFF ever showed up in neff_dir.
    neff_dir = os.path.join(a.profile_root, "neff-output")
    os.makedirs(neff_dir, exist_ok=True)
    os.environ["NEURON_RT_INSPECT_ENABLE"] = "1"
    os.environ["NEURON_RT_INSPECT_DEVICE_PROFILE"] = "1"
    os.environ["NEURON_RT_INSPECT_OUTPUT_DIR"] = neff_dir
    import torch_neuronx  # noqa: F401  (registers the "neuron" device)

    lnc_and_env = log_lnc_and_env()
    rejection_source = locate_scaled_mm_rejection_source()
    fallback_source = locate_fallback_mechanism_source()
    dtype_translation = probe_torchao_dtype_translation()
    # Must run before any other probe touches a device tensor: torch_neuronx's distributed
    # backend asserts the Neuron runtime is NOT YET initialized when dist.init_process_group
    # runs (a real run hit "AssertionError: Neuron runtime should not be initialized before the
    # init_process_group" when this ran after other probes had already created device tensors).
    fsdp2_vs_no_fsdp2 = probe_fsdp2_vs_no_fsdp2(neff_dir=neff_dir)
    op_level_evidence = probe_float8_linear_op_level_evidence()
    cpu_fallback_check = probe_cpu_fallback_check(neff_dir=neff_dir)
    scaled_mm_fwd = probe_scaled_mm()
    scaled_mm_bwd = probe_scaled_mm_backward(scaled_mm_fwd)
    # Captures each recipe's own 2nd-execution NEFF inline (see its docstring) -- no separate
    # re-run needed, and no risk of torch_neuronx's compile cache silently reusing an
    # already-compiled NEFF and producing no new file for a later re-run to find.
    float8_linear = probe_float8_linear_training(neff_dir=neff_dir)

    # Pick exactly one config's NEFF to send to phase 2. Priority: (1) the all-e5m2
    # `Float8LinearConfig` case from `probe_fsdp2_vs_no_fsdp2` -- no FSDP2 first, then with
    # FSDP2, then the fallback-blocked no-FSDP2 variant -- since this is the one scale
    # configuration this round's own `probe_scaled_mm()` and the SDK 2.34.0 release notes
    # together suggest might actually reach the Tensor Engine in float8 on this chip, and the
    # question main asked this round to settle; (2) the fallback-BLOCKED run from
    # `probe_cpu_fallback_check`, if it ran -- strong evidence on its own (it succeeded even
    # with torch-neuronx's CPU-fallback-for-unimplemented-ops mechanism forced off, so a MATMUL
    # instruction found there cannot be a CPU-fallback artifact); (3) otherwise the default
    # (fallback-allowed) run from the same check, to see whether the instruction table is
    # empty/CPU-only for the run that originally looked like a success; (4) otherwise any
    # Float8LinearConfig recipe that ran; (5) otherwise the raw torch._scaled_mm probe.
    capture_config = None
    neff_path = None
    for key in ("no_fsdp2_e5m2_full", "with_fsdp2_e5m2_full", "no_fsdp2_e5m2_full_fallback_blocked"):
        if fsdp2_vs_no_fsdp2[key].get("ran"):
            capture_config = ("fsdp2_vs_no_fsdp2", key)
            neff_path = fsdp2_vs_no_fsdp2[key].get("neff_path")
            break
    if capture_config is None and cpu_fallback_check["fallback_blocked"].get("ran"):
        capture_config = ("cpu_fallback_check", "fallback_blocked")
        neff_path = cpu_fallback_check["fallback_blocked"].get("neff_path")
    elif capture_config is None and cpu_fallback_check["default_fallback_allowed"].get("ran"):
        capture_config = ("cpu_fallback_check", "default_fallback_allowed")
        neff_path = cpu_fallback_check["default_fallback_allowed"].get("neff_path")
    if capture_config is None:
        ran_recipes = [r for r in float8_linear if r.get("ran")]
        if ran_recipes:
            chosen = next((r for r in ran_recipes if r["recipe"] == "tensorwise"), ran_recipes[0])
            capture_config = ("float8_linear", chosen["recipe"])
            neff_path = chosen.get("neff_path")
    if capture_config is None:
        for r in scaled_mm_fwd:
            if r.get("ran"):
                capture_config = ("scaled_mm", r["dtype"], r["granularity"])
                dev = __import__("torch").device("neuron")
                neff_path = run_capture_candidate(dev, capture_config, neff_dir)
                break

    capture_plan = {"capture_config": capture_config, "neff_path": neff_path,
                     "profile_dir": os.path.join(a.profile_root, "profile")}
    if capture_config is not None and neff_path is None:
        capture_plan["reason"] = f"no new NEFF appeared under {neff_dir} for {capture_config}"
    log(f"capture candidate {capture_config}: neff_path={neff_path}")

    os.makedirs(os.path.dirname(a.capture_plan) or ".", exist_ok=True)
    with open(a.capture_plan, "w") as f:
        json.dump(capture_plan, f)

    result = {
        "lnc_and_env": lnc_and_env,
        "scaled_mm_rejection_source": rejection_source,
        "fallback_mechanism_source": fallback_source,
        "torchao_dtype_translation": dtype_translation,
        "float8_linear_op_level_evidence": op_level_evidence,
        "cpu_fallback_check": cpu_fallback_check,
        "fsdp2_vs_no_fsdp2": fsdp2_vs_no_fsdp2,
        "probe_scaled_mm": scaled_mm_fwd,
        "probe_scaled_mm_backward": scaled_mm_bwd,
        "probe_float8_linear_training": float8_linear,
        # True means only that a torch._scaled_mm/Float8Linear forward under an fp8-labeled config
        # completed without raising -- not that the matmul it ran computed in FP8 (see README's "How to
        # tell an FP8 matmul actually ran": the e5m2 cases that make this True dispatch plain
        # aten.mm.default, and the tensorwise/rowwise decomposition upcasts to float32 before the @).
        "any_fp8_labeled_config_forward_completed": any(r.get("ran") for r in scaled_mm_fwd) or any(r.get("ran") for r in float8_linear)
        or any(v.get("ran") for v in fsdp2_vs_no_fsdp2.values()),
        "capture_config": capture_config,
        "instruction_level_evidence": None,  # phase 2 (--capture-only) fills this in if captured
    }
    # Only consistency/invariant assertions go in "checks" (result_line.py's "passed" requires
    # every check to be true); a probe's own expected-negative findings (e.g. backward not
    # implemented, e5m2's full config not dispatching) are real evidence, not a failed run, so
    # they stay as plain data under the top-level keys above instead of gating "passed".
    result["checks"] = {
        "any_fp8_labeled_config_forward_completed": result["any_fp8_labeled_config_forward_completed"],
        "no_fsdp2_and_with_fsdp2_same_outcome": fsdp2_vs_no_fsdp2.get("no_fsdp2", {}).get("ran")
        == fsdp2_vs_no_fsdp2.get("with_fsdp2", {}).get("ran"),
    }
    with open(a.result_file, "w") as f:
        json.dump(result, f, indent=2)
    log(f"any_fp8_labeled_config_forward_completed={result['any_fp8_labeled_config_forward_completed']}; wrote {a.result_file}")


def run_capture_only(a) -> None:
    with open(a.capture_plan) as f:
        plan = json.load(f)
    with open(a.result_file) as f:
        out = json.load(f)

    capture_config = plan.get("capture_config")
    if capture_config is None:
        out["instruction_level_evidence"] = {
            "profiled": False, "reason": "no config ran in phase 1; nothing to capture"}
    elif not plan.get("neff_path"):
        out["instruction_level_evidence"] = {
            "profiled": False, "reason": plan.get("reason", "no NEFF recorded in the capture plan")}
    else:
        display_name = "-".join(str(x) for x in capture_config)
        log(f"profiling NEFF {plan['neff_path']} for {capture_config} ...")
        out["instruction_level_evidence"] = profile_matmul_instruction_dtype(
            plan["neff_path"], plan["profile_dir"], display_name)
    log(f"instruction_level_evidence={out['instruction_level_evidence']}")
    with open(a.result_file, "w") as f:
        json.dump(out, f, indent=2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--result-file", required=True)
    p.add_argument("--profile-root", default="/work/scale-probe-profile")
    p.add_argument("--capture-plan", default="/work/scale-probe-profile/plan.json")
    p.add_argument("--capture-only", action="store_true")
    a = p.parse_args()
    if a.capture_only:
        run_capture_only(a)
    else:
        run_probe_phase1(a)


if __name__ == "__main__":
    main()
