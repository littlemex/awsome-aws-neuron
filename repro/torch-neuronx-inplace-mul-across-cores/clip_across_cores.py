"""Gradient clipping fails when the gradients live on two NeuronCores of one process.

Run on one trn2.3xlarge (LNC=2, 4 logical NeuronCores visible to the process):

    python3 clip_across_cores.py

A model loaded with device_map="auto" is spread over every visible NeuronCore (Hugging Face TRL does this by
default for a model given by path), so its gradients live on neuron:0 and neuron:1. torch's clipping computes the
total norm on the first gradient's device, copies the clip coefficient to every other device, and scales each
device's gradients in place. The same calls pass when all gradients are on one core.
"""
import torch


def run(name, fn):
    try:
        fn()
        torch.accelerator.synchronize()
        print(f"[PASS] {name}", flush=True)
    except Exception as exc:
        print(f"[FAIL] {name}: {type(exc).__name__}: {str(exc).splitlines()[0][:160]}", flush=True)


def params_on(devices, n=8):
    ps = []
    for i in range(n):
        p = torch.nn.Parameter(torch.randn(64, 64, device=devices[i % len(devices)]))
        p.grad = torch.randn_like(p) * 100
        ps.append(p)
    torch.accelerator.synchronize()
    return ps


d0, d1 = torch.device("neuron:0"), torch.device("neuron:1")
for devs in ([d0], [d1]):
    for foreach in (None, False):
        ps = params_on(devs)
        run(f"one core {devs[0]}: clip_grad_norm_(foreach={foreach})",
            lambda: torch.nn.utils.clip_grad_norm_(ps, 1.0, foreach=foreach))
for foreach in (None, False):
    ps = params_on([d1, d0])
    run(f"two cores neuron:1 + neuron:0: clip_grad_norm_(foreach={foreach})",
        lambda: torch.nn.utils.clip_grad_norm_(ps, 1.0, foreach=foreach))
ps = params_on([d1, d0])
total = torch.tensor(5000.0, device=d1)
run("two cores: clip_grads_with_norm_ with a total norm created on neuron:1",
    lambda: torch.nn.utils.clip_grads_with_norm_(ps, 1.0, total))
ps = params_on([d1, d0])
run("two cores: get_total_norm only", lambda: torch.nn.utils.get_total_norm([p.grad for p in ps]))
