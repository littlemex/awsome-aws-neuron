"""The two pieces of a Neuron HBM tensor's NIXL registration that no public nixl or torch_neuronx
API gives you: the raw HBM virtual address of a torch "neuron" tensor, and which EFA interface sits
behind a given Neuron device. Both are adapted from verl-project/verl-hardware-plugin's NixlEndpoint,
commit 2c3591439bdc77b0a0cb4ff37a9648bbfc42bda9, file
verl_hardware_plugin/accelerators/neuron/weight_sync/nixl_transport.py
(https://github.com/verl-project/verl-hardware-plugin/blob/2c3591439bdc77b0a0cb4ff37a9648bbfc42bda9/verl_hardware_plugin/accelerators/neuron/weight_sync/nixl_transport.py#L75-L182),
the same source examples/training/grpo-verl already carries for the single-device case, and the
same mapping micro-benchmarks/nixl-weight-transfer/nixl_common.py uses for its multi-device fanout.
"""
import ctypes
import os
from pathlib import Path

EFA_ADDR_TABLE = ("c9", "b4", "b3", "ca", "6c", "57", "56", "6d", "98", "83", "82", "99", "f5", "e0", "df", "f6")


def efa_interface(device: int) -> str:
    """The ibdev name of the EFA interface paired with physical Neuron device `device` (0-15 on trn2.48xlarge)."""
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
