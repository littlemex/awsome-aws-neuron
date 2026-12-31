# Repro: a jitted function with a zero-element array argument fails on Neuron

A `jax.jit` function that takes a zero-element array (shape `(0,)`) and uses it is rejected by the Neuron runtime when the array is not the last argument:

```text
ERROR  TDRV:kbl_model_verify_io_tensor_set  Unable to find input tensor input2 in input set
JaxRuntimeError: INTERNAL: nrta_execute_schedule failed during executable submission. [General]: [NRT_INVALID] status_code=2. NRT rejected an invalid runtime object, operation descriptor, or input.
```

The name of the missing input follows the position of the zero-element argument: `input2` when it is the second of three arguments, `input1` when it is the first of two. It passes when the zero-element array is the last argument, or when it is not used.

The common way to get there is a whole-array update of a 0-d array: `jnp.float32(1).at[()].set(2.0)` lowers to `jit(scatter)` with arguments `(f32[], i32[0], f32[])`, the zero-element array being the scatter indices, and fails the same way. Tunix's GRPO trainer hits it this way in its train step.

## Environment

| Item | Value |
|---|---|
| Instance | trn2.3xlarge (1 Trainium2 device, LNC=2), one logical NeuronCore |
| Container | `public.ecr.aws/neuron/jax-training-neuronx:0.11.2-neuronx-py314-sdk2.34.0-ubuntu26.04` |
| jax / libneuronxla / neuronx-cc | 0.11.2 / 3.0.12874.0+58b56c76 / 2.29.16866.0+afdc7c06 (Neuron SDK 2.34.0) |

## Run

```bash
kubectl create configmap repro-zero-size-argument --from-file=zero_size_argument.py
kubectl apply -f job.yaml
kubectl wait --for=condition=complete job/repro-zero-size-argument --timeout=30m
kubectl logs job/repro-zero-size-argument
```

On the instance itself, inside the container: `NEURON_RT_VISIBLE_CORES=0 python3 zero_size_argument.py`.

## Observed output

```text
[PASS] (f32, i32[1], f32) -> (a + c, z.sum())  control: one-element array
[PASS] (f32, i32[0], f32) -> a + c             zero-element array not used
ERROR  TDRV:kbl_model_verify_io_tensor_set  Unable to find input tensor input2 in input set
[FAIL] (f32, i32[0], f32) -> (a + c, z.sum())  zero-element array used: JaxRuntimeError: INTERNAL: nrta_execute_schedule failed during executable submission. [General]: [NRT_INVALID] status_code=2. ...
[PASS] (f32, i32[0]) -> (a, z.sum())           zero-element array last
ERROR  TDRV:kbl_model_verify_io_tensor_set  Unable to find input tensor input1 in input set
[FAIL] (i32[0], f32) -> (z.sum(), a)           zero-element array first: JaxRuntimeError: INTERNAL: nrta_execute_schedule failed during executable submission. [General]: [NRT_INVALID] status_code=2. ...
ERROR  TDRV:kbl_model_verify_io_tensor_set  Unable to find input tensor input2 in input set
[FAIL] 0-d x.at[()].set(2.0)                    jit(scatter) with i32[0] indices: JaxRuntimeError: INTERNAL: nrta_execute_schedule failed during executable submission. [General]: [NRT_INVALID] status_code=2. ...
[PASS] 1-d y.at[0].set(2.0)                     control: non-empty indices
```

## What is known so far

The compiled module of the Tunix case keeps a NEFF input name per argument position (`neff_input_names` `input0`, `input1`, `input2` on the three arguments), and the NEFF it produces declares only `input0` and `input2`: the zero-element argument has no input in the NEFF. The runtime then reports `input2` missing, which fits the caller passing the remaining two buffers under the names `input0` and `input1`. When the zero-element argument is last, the remaining names are contiguous and the call passes.
