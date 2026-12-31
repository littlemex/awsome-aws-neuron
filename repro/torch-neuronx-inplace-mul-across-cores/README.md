# Repro: gradient clipping across two NeuronCores of one process

`torch.nn.utils.clip_grad_norm_` fails at execution when a module's gradients live on two NeuronCores of the same process (`neuron:0` and `neuron:1`). The same calls pass when every gradient is on one core, whichever core it is. Computing the total norm across the two cores passes; the in-place scaling of the gradients fails, with or without `foreach`.

This is what happens when a Hugging Face model is loaded with `device_map="auto"` on a trn2.3xlarge, which has four logical NeuronCores visible: Accelerate spreads the layers over them. TRL's trainers do this by default for a model given by path, so `GRPOTrainer` fails on its gradient clipping.

## Environment

| Item | Value |
|---|---|
| Instance | trn2.3xlarge (1 Trainium2 device, LNC=2, 4 logical NeuronCores) |
| Container | `public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` |
| torch / torch-neuronx | 2.14.0 / 2.14.3.1.4+c2c6277 (Neuron SDK 2.34.0) |

## Run

```bash
kubectl create configmap repro-inplace-mul-across-cores --from-file=clip_across_cores.py
kubectl apply -f job.yaml
kubectl wait --for=condition=complete job/repro-inplace-mul-across-cores --timeout=30m
kubectl logs job/repro-inplace-mul-across-cores
```

On the instance itself, inside the container: `python3 clip_across_cores.py`.

## Observed output

```text
[PASS] one core neuron:0: clip_grad_norm_(foreach=None)
[PASS] one core neuron:0: clip_grad_norm_(foreach=False)
[PASS] one core neuron:1: clip_grad_norm_(foreach=None)
[PASS] one core neuron:1: clip_grad_norm_(foreach=False)
[FAIL] two cores neuron:1 + neuron:0: clip_grad_norm_(foreach=None): RuntimeError: NRT Execution error occurred on Neuron for operation=aten::_foreach_mul_.Tensor
[FAIL] two cores neuron:1 + neuron:0: clip_grad_norm_(foreach=False): RuntimeError: NRT Execution error occurred on Neuron for operation=aten::mul_.Tensor
[FAIL] two cores: clip_grads_with_norm_ with a total norm created on neuron:1: RuntimeError: NRT Execution error occurred on Neuron for operation=aten::_foreach_mul_.Tensor
[PASS] two cores: get_total_norm only
```

## What is known so far

- torch's `_clip_grads_with_norm_` computes `clip_coef = max_norm / (total_norm + 1e-6)` on the device of `total_norm`, then for each device group runs `torch._foreach_mul_(device_grads, clip_coef_clamped.to(device))`.
- The same operations pass when the script synchronizes the device after every step (`torch.accelerator.synchronize()`), so the failure depends on several cores' work being in flight together.
- Running the `neuron:0` half first and then scaling the `neuron:1` gradients by the coefficient that was just copied to `neuron:0` also fails. After that failure, the next operation in the same process did not return within 20 minutes.
- Workaround: keep the model on one NeuronCore (`device_map=None`).
