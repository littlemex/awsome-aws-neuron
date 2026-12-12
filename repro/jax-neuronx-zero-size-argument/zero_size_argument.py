"""A jitted function that takes a zero-element array and also uses it is rejected by the Neuron runtime:
"Unable to find input tensor input2 in input set", then NRT_INVALID.

Run on one trn2.3xlarge in the jax-training-neuronx container:

    NEURON_RT_VISIBLE_CORES=0 python3 zero_size_argument.py

The everyday way to get such a function is a whole-array update of a 0-d array, `x.at[()].set(v)`: JAX lowers it
to jit(scatter) with arguments (f32[], i32[0], f32[]), the zero-element array being the scatter indices. Tunix's
GRPO train step hits it this way through a module of this shape:
    func @main(%arg0: tensor<f32>, %arg1: tensor<0xi32>, %arg2: tensor<f32>)
The compiler names the NEFF inputs after the argument positions and drops the zero-element one, so the NEFF
declares input0 and input2.
"""
import jax
import jax.numpy as jnp


def run(name, fn, *args):
    try:
        jax.block_until_ready(fn(*args))
        print(f"[PASS] {name}", flush=True)
    except Exception as exc:
        print(f"[FAIL] {name}: {type(exc).__name__}: {str(exc).splitlines()[0][:150]}", flush=True)


s = jnp.float32(1.0)
z = jnp.zeros((0,), jnp.int32)
run("(f32, i32[1], f32) -> (a + c, z.sum())  control: one-element array", jax.jit(lambda a, z, c: (a + c, z.sum())), s, jnp.zeros((1,), jnp.int32), s)
run("(f32, i32[0], f32) -> a + c             zero-element array not used", jax.jit(lambda a, z, c: a + c), s, z, s)
run("(f32, i32[0], f32) -> (a + c, z.sum())  zero-element array used", jax.jit(lambda a, z, c: (a + c, z.sum())), s, z, s)
run("(f32, i32[0]) -> (a, z.sum())           zero-element array last", jax.jit(lambda a, z: (a + 1, z.sum())), s, z)
run("(i32[0], f32) -> (z.sum(), a)           zero-element array first", jax.jit(lambda z, a: (z.sum(), a + 1)), z, s)
run("0-d x.at[()].set(2.0)                    jit(scatter) with i32[0] indices", lambda x: x.at[()].set(2.0), s)
run("1-d y.at[0].set(2.0)                     control: non-empty indices", lambda y: y.at[0].set(2.0), jnp.zeros((3,)))
