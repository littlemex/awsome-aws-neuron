"""Shared helpers for the nixl-weight-transfer scripts (fanout_bench.py, tensor_bench.py).

Neuron-HBM registration with nixl's LIBFABRIC backend needs two pieces that are not part of any
public nixl or torch_neuronx API: which EFA interface sits behind a given Neuron device (there is
one EFA per device on trn2.48xlarge, not one shared NIC), and the raw HBM virtual address of a
torch "neuron" tensor (nixl's register_memory() only knows how to walk a CPU tensor's storage, not
a Neuron one). Both are adapted from verl-project/verl-hardware-plugin's NixlEndpoint, commit
2c3591439bdc77b0a0cb4ff37a9648bbfc42bda9, file
verl_hardware_plugin/accelerators/neuron/weight_sync/nixl_transport.py
(https://github.com/verl-project/verl-hardware-plugin/blob/2c3591439bdc77b0a0cb4ff37a9648bbfc42bda9/verl_hardware_plugin/accelerators/neuron/weight_sync/nixl_transport.py#L75-L182),
the same source this repository's own examples/training/grpo-verl already carries for the single-
device case. This module generalizes it to an explicit physical device index (0-15 on
trn2.48xlarge) instead of a NeuronCore id, which is what a device-parallel transfer needs.

EFA_ADDR_TABLE maps a Neuron device's /dev/neuronN minor number to the PCI bus address of the EFA
NIC wired to the same PCIe root complex as that device (same-NUMA, same-switch pairing, not an
arbitrary assignment) -- confirmed on this cluster (see README.md, "Device-to-EFA pairing") by
walking /sys/bus/pci/devices/0000:<addr>:00.0/infiniband for every entry and checking each
resolves to a distinct rdmap interface.
"""
import ctypes
import os
from pathlib import Path

EFA_ADDR_TABLE = ("c9", "b4", "b3", "ca", "6c", "57", "56", "6d", "98", "83", "82", "99", "f5", "e0", "df", "f6")

# trn2.48xlarge exposes 64 logical NeuronCores (torch.device("neuron:0") .. ("neuron:63")) over 16
# physical devices, 4 logical cores per device (NEURON_LOGICAL_NC_CONFIG=2 default -> device =
# core * 2 // 8 = core // 4); any core in a device's block of 4 lands the tensor's HBM allocation
# on that device; this module always uses the block's first core.
CORES_PER_DEVICE = 4


def torch_device(device: int) -> str:
    """The torch device string for the first logical NeuronCore of physical device `device`."""
    return f"neuron:{device * CORES_PER_DEVICE}"


def efa_interface(device: int) -> str:
    """The ibdev name of the EFA interface paired with physical Neuron device `device` (0-15)."""
    product = Path("/sys/devices/virtual/dmi/id/product_name").read_text().strip()
    if not product.startswith("trn2"):
        raise RuntimeError(f"EFA-per-device mapping needs Trainium2, got {product!r}")
    node = Path(f"/dev/neuron{device}")
    if not node.is_char_device():
        raise RuntimeError(f"No Neuron character device for device {device}")
    host_device = os.minor(node.stat().st_rdev)
    if not 0 <= host_device < len(EFA_ADDR_TABLE):
        raise RuntimeError(f"No Trainium2 EFA mapping for device {host_device}")
    interfaces = sorted(Path(f"/sys/bus/pci/devices/0000:{EFA_ADDR_TABLE[host_device]}:00.0/infiniband").iterdir())
    if not interfaces:
        raise RuntimeError(f"No EFA interface for device {device}")
    return interfaces[0].name


def slot_address(buffer) -> tuple:
    """The (virtual address, size in bytes) of a torch "neuron" tensor's whole HBM allocation."""
    import torch
    from torch_neuronx import _C

    torch.neuron.synchronize(torch.neuron.current_device())
    capsule = _C._get_nrt_tensor_capsule(buffer)
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype = ctypes.c_void_p
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    handle = get_pointer(capsule, b"nrt_tensor_t")
    runtime = ctypes.CDLL("libnrt.so.1")
    runtime.nrt_tensor_get_va.restype = ctypes.c_void_p
    runtime.nrt_tensor_get_va.argtypes = [ctypes.c_void_p]
    runtime.nrt_tensor_get_size.restype = ctypes.c_size_t
    runtime.nrt_tensor_get_size.argtypes = [ctypes.c_void_p]
    address = runtime.nrt_tensor_get_va(handle)
    size = runtime.nrt_tensor_get_size(handle)
    expected = buffer.numel() * buffer.element_size()
    if not address or size != expected:
        raise RuntimeError(f"nixl slot does not own its entire HBM allocation: expected {expected}, got {size}")
    return int(address), int(size)


def qwen3_8b_like_tensors(dtype_bytes: int = 2) -> list:
    """Tensor (name, numel) list shaped like a dense ~8B decoder (Qwen3-8B's published config:
    36 layers, hidden_size 4096, 32 query heads, 8 kv heads (head_dim 128), intermediate_size
    12288, vocab_size 151936, plus q/k-norm -- https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json),
    a stand-in for "many small tensors" rather than a real checkpoint: a weight-sync transfer
    moves one tensor per named parameter regardless of which model it came from, so the shapes
    below only need to reproduce that per-layer tensor *count*, not this exact architecture.
    Returns about 400 tensors (6 per layer x 36 layers + 7 top-level), derived from the layer
    count and per-layer tensor kinds below rather than a literal hardcoded total.
    """
    hidden, heads, kv_heads, head_dim = 4096, 32, 8, 128
    intermediate, vocab, layers = 12288, 151936, 36
    per_layer = {
        "input_layernorm": (hidden,),
        "self_attn.q_proj": (heads * head_dim, hidden),
        "self_attn.k_proj": (kv_heads * head_dim, hidden),
        "self_attn.v_proj": (kv_heads * head_dim, hidden),
        "self_attn.o_proj": (hidden, heads * head_dim),
        "self_attn.q_norm": (head_dim,),
        "self_attn.k_norm": (head_dim,),
        "post_attention_layernorm": (hidden,),
        "mlp.gate_proj": (intermediate, hidden),
        "mlp.up_proj": (intermediate, hidden),
        "mlp.down_proj": (hidden, intermediate),
    }
    top_level = {
        "embed_tokens": (vocab, hidden),
        "norm": (hidden,),
        "lm_head": (vocab, hidden),
    }
    tensors = []
    for name, shape in top_level.items():
        tensors.append((name, shape))
    for layer in range(layers):
        for name, shape in per_layer.items():
            tensors.append((f"layers.{layer}.{name}", shape))
    out = []
    for name, shape in tensors:
        numel = 1
        for d in shape:
            numel *= d
        out.append((name, numel * dtype_bytes))
    return out
