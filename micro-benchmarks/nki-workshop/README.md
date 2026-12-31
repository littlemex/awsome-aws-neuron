# NKI workshop: kernels from the roofline bound to many cores

This directory holds every kernel of a step-by-step workshop on [NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/index.html) on `trn2.48xlarge`, and one script that runs them all. Each case is a small NKI kernel together with seeded inputs and a NumPy reference. `run.sh` compiles the kernel to a NEFF in a pinned public Neuron image, executes it on a NeuronCore through `nrtpy` (the Python binding of the Neuron runtime), compares the output with NumPy, and times it with the device clock. The cases follow one axis: the roofline bound of one operation on one core, then more operations in one kernel (fusion, two engines, pipelining, an MoE expert, attention), then more cores (the two physical cores of a logical core, 64 logical cores, collectives with `nccom-test`).

Unlike [`../nki-roofline`](../nki-roofline), which profiles probes that compute nothing useful with `neuron-explorer`, every kernel here computes a checked result, and the run needs no profiler. The two directories answer different questions: `nki-roofline` gives per-engine busy intervals for a fixed set of probes; this directory gives readable reference kernels whose output is verified, plus the multi-core and collective measurements.

## What is measured

The cases are listed by `python3 workshop.py cases` (inside the image, since it imports NumPy) and grouped by chapter:

| Chapter | Cases | Kernel | What it shows |
|---|---|---|---|
| first-kernel | `copy_f512`, `add_f512` | `kernels/basics.py` | The smallest kernels and the fixed launch cost |
| dma | `stream_b{512,2048,8192}_q{1,2}`, `stream_p{4..128}_c2048`, `stream_p128_c512_{contiguous,strided}` | `basics.stream`, `basics.stream_shape` | HBM → SBUF bandwidth against block size, trigger queues, partitions and stride |
| tensore | `matmul_k{128,1024}_m{128,1}_n512` | `basics.matmul` | K-tiled matmul accumulated in PSUM |
| scalar-vector | `act_{relu,silu,exp,square}` | `basics.activation` | ScalarE activations |
| fusion | `mm_relu_{fused,hbm}`, `rmsnorm_qkv_{fused,hbm}_t{1,128}` | `kernels/combine.py` | Reading PSUM directly against a round trip through HBM |
| two-engines | `two_engines_{mm,act,both}` | `combine.two_engines` | TensorE and ScalarE work in one kernel |
| tiling | `matmul_tiled_*` | `kernels/shapes.py` | `[128, 512]` output tiles for any size |
| layout | `transpose_128x4096`, `gate_*` | `shapes.transpose`, `shapes.elementwise_gate` | Which axis goes on the partitions |
| pipelining | `stream_exp_depth{1,2,4}` | `shapes.stream_exp` | Buffer depth between DMA and compute |
| low-precision | `matmul_{bf16,fp8}_k1024`, `matmul_rate_{bf16,fp8,fp8_double}` | `shapes.matmul_rate` | BF16, FP8 and the FP8 double-row mode of NeuronCore-v3 |
| expert | `expert_{relu2,swiglu}_t{1,128}` | `kernels/models.py` | One MoE expert FFN, ReLU² against SwiGLU |
| sparse-rows | `gather_rows_4096x1024` | `models.gather_rows` | Indirect DMA of selected rows |
| rmsnorm, attention | `rmsnorm_t{1,128}`, `attention_s{512,2048}` | `models.rmsnorm`, `models.attention` | RMSNorm and FlashAttention-style attention with online softmax |
| cores | `*_grid1`, `*_grid2`, `*_griddefault`, `*_long_*`, `stream_1g_*` | `basics.stream_split`, `shapes.matmul_tiled`, `shapes.matmul_rate` | One against two physical cores, and the inputs of the multi-core probe |
| follow-ups | `stream_p128_c{256,64}_*`, `stream_b{1024,4096,16384}_q2`, `act_seq_*`, `two_step_{fused,hbm}`, `stream_dtype_{fp32,bf16,fp8}`, `matmul_resident_*`, `matvec_{token,weight}_stationary`, `matmul_rate_bf16_r*`, `live_blocks_*`, `gather_rows_batched_m*`, `count_nonzero_f*` | `kernels/extras.py`, `shapes.matmul_rate` | One question each: stride and run length, DMA size per instruction, switching activation functions, an element-wise round trip through HBM, the same elements in smaller types, keeping a matrix resident in SBUF, which operand of a matrix-vector product is stationary, the length of an unrolled instruction stream, reading only live row blocks, several rows per indirect DMA, and `nonzero_with_count` |

Every case runs on one physical core (a grid of 1) unless its name says otherwise. With `NEURON_LOGICAL_NC_CONFIG=2`, a kernel launched without a grid gets two programs, one per physical core of the logical core (`griddefault`); a kernel that does not split its work by `nl.program_id` then does the same work on both.

The multi-core probe (`workshop.py cores`) loads one built NEFF on 1, 2, 4, 16 and 64 logical cores at once, one host thread per core, and reports the time per execution of each core. The collectives sweep (`collectives.sh`) runs `nccom-test` for `all_reduce`, `all_gather`, `reduce_scatter` and `all_to_all` on 4 to 64 ranks, BF16, from 8 B to 512 MiB.

## Prerequisites

- A `trn2.48xlarge` with the Neuron driver and `aws-neuronx-tools` on the host, for example the Deep Learning AMI Neuron (Ubuntu 24.04). `run.sh` uses `neuron-ls` and `nccom-test` from `/opt/aws/neuron/bin` and mounts `/opt/aws/neuron/lib` into the container.
- Docker, and a user that can run it and open `/dev/neuron*`.
- No other job on the NeuronCores while it runs: the probe and the collectives use all 64 logical cores.
- About 30 GB of disk for the image and the built NEFFs, and network access to `public.ecr.aws` and `pip.repos.neuron.amazonaws.com`.

The kernels are compiled and run in the public image `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04`, pinned by digest in `run.sh`, which carries `nki` 0.7.0 and `neuronx-cc` 2.28. The image does not ship `nrtpy`; each container installs the pinned `nrtpy==2.36.47+16ab5d80` from the Neuron pip repository first.

## Run

```bash
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron
micro-benchmarks/nki-workshop/run.sh
```

`run.sh` writes `cases.jsonl` (one line per case: `correct`, `max_rel_err`, `device_us_mean`, `device_us_min`), `cores.jsonl`, `collectives/<op>_r<ranks>.json` and the combined `nki-workshop-result.json` to `RESULT_DIR` (default `~/awsome-aws-neuron-results/nki-workshop`), and prints a table. It exits 0 only when every case matches NumPy. Optional environment variables: `RESULT_DIR`, `CORE` (the logical core for the cases, default 0), `SKIP_COLLECTIVES=1`, and `ALLOW_DIRTY=1` to run with uncommitted changes in this directory.

To skip the collectives sweep, which takes most of the time:

```bash
SKIP_COLLECTIVES=1 micro-benchmarks/nki-workshop/run.sh
```

To run only part of the collectives sweep:

```bash
OPS=all_reduce RANKS="8 64" micro-benchmarks/nki-workshop/collectives.sh
```

To run the parameter sweeps of `sweeps.py` (matmul shapes, FP8, the ScalarE instruction count, the DMA size grid and the pipeline depth), all groups or only some:

```bash
micro-benchmarks/nki-workshop/sweeps.sh
```

```bash
micro-benchmarks/nki-workshop/sweeps.sh act_rate exp_depth
```

`sweeps.sh` writes one line per point to `RESULT_DIR/sweeps.jsonl` (default `~/awsome-aws-neuron-results/nki-workshop-sweeps`), in the same format as `cases.jsonl`.

## Results

Device time (mean of 20 executions, device clock, one physical core unless the case name says `grid2` or `griddefault`) from the run of the Verified environment row below. Every case matched NumPy.

| Case | µs | | Case | µs |
|---|---:|---|---|---:|
| `copy_f512` | 15.9 | | `matmul_rate_fp8_double` | 240.0 |
| `add_f512` | 17.5 | | `matmul_rate_bf16_griddefault` | 241.6 |
| `stream_b512_q1` | 496.9 | | `matmul_rate_bf16_long_grid1` | 10502.3 |
| `stream_b512_q2` | 261.9 | | `stream_1g_grid1` | 2581.5 |
| `stream_b2048_q1` | 139.2 | | `matmul_rate_bf16_long_griddefault` | 10504.1 |
| `stream_b2048_q2` | 109.6 | | `stream_1g_griddefault` | 1555.3 |
| `stream_b8192_q1` | 99.2 | | `expert_relu2_t1` | 239.5 |
| `stream_b8192_q2` | 99.2 | | `expert_swiglu_t1` | 338.9 |
| `stream_p4_c2048` | 639.3 | | `expert_relu2_t128` | 244.3 |
| `stream_p16_c2048` | 169.7 | | `expert_swiglu_t128` | 344.2 |
| `stream_p32_c2048` | 98.3 | | `gather_rows_4096x1024` | 19.1 |
| `stream_p64_c2048` | 101.6 | | `rmsnorm_t1` | 37.5 |
| `stream_p128_c2048` | 59.2 | | `rmsnorm_t128` | 55.3 |
| `stream_p128_c512_contiguous` | 64.6 | | `attention_s512` | 31.4 |
| `stream_p128_c512_strided` | 65.2 | | `attention_s2048` | 235.8 |
| `matmul_k128_m128_n512` | 17.0 | | `stream_p128_c256_contiguous` | 87.1 |
| `matmul_k1024_m128_n512` | 27.9 | | `stream_p128_c256_strided` | 87.4 |
| `matmul_k1024_m1_n512` | 28.0 | | `stream_p128_c64_contiguous` | 261.7 |
| `act_relu` | 21.6 | | `stream_p128_c64_strided` | 261.8 |
| `act_silu` | 21.6 | | `stream_b1024_q2` | 155.6 |
| `act_exp` | 21.7 | | `stream_b4096_q2` | 102.9 |
| `act_square` | 21.7 | | `stream_b16384_q2` | 98.2 |
| `mm_relu_fused` | 114.6 | | `act_seq_relu` | 100.3 |
| `mm_relu_hbm` | 121.5 | | `act_seq_exp` | 100.4 |
| `rmsnorm_qkv_fused_t1` | 41.4 | | `act_seq_relu_exp` | 100.3 |
| `rmsnorm_qkv_hbm_t1` | 44.5 | | `two_step_fused` | 233.4 |
| `rmsnorm_qkv_fused_t128` | 42.0 | | `two_step_hbm` | 410.8 |
| `rmsnorm_qkv_hbm_t128` | 57.1 | | `stream_dtype_fp32` | 103.6 |
| `two_engines_mm` | 74.1 | | `stream_dtype_bf16` | 64.9 |
| `two_engines_act` | 101.8 | | `stream_dtype_fp8` | 53.2 |
| `two_engines_both` | 101.8 | | `matmul_resident_2048x2048x2048` | 249.1 |
| `matmul_tiled_128x512x1024` | 27.8 | | `matvec_token_stationary` | 248.0 |
| `matmul_tiled_1024x1024x1024` | 96.3 | | `matvec_weight_stationary` | 146.0 |
| `matmul_tiled_2048x2048x2048` | 616.1 | | `live_blocks_2_contiguous` | 24.4 |
| `matmul_tiled_2048x2048x2048_grid1` | 615.5 | | `live_blocks_2_indirect` | 28.9 |
| `matmul_tiled_2048x2048x2048_grid2` | 335.7 | | `live_blocks_4_contiguous` | 29.5 |
| `matmul_tiled_2048x2048x2048_griddefault` | 335.6 | | `live_blocks_4_indirect` | 33.9 |
| `stream_256m_grid1` | 659.7 | | `live_blocks_8_contiguous` | 39.4 |
| `stream_256m_grid2` | 403.2 | | `live_blocks_8_indirect` | 43.7 |
| `stream_256m_griddefault` | 403.1 | | `gather_rows_batched_m1` | 19.1 |
| `transpose_128x4096` | 42.1 | | `gather_rows_batched_m4` | 23.9 |
| `gate_1x8192` | 44.1 | | `gather_rows_batched_m16` | 41.1 |
| `gate_128x64` | 17.2 | | `matmul_rate_bf16_r4096` | 902.8 |
| `gate_128x8192` | 81.3 | | `matmul_rate_bf16_r8192` | 1786.9 |
| `stream_exp_depth1` | 510.1 | | `matmul_rate_bf16_r9472` | 2063.4 |
| `stream_exp_depth2` | 267.0 | | `matmul_rate_bf16_r9536` | 6119.6 |
| `stream_exp_depth4` | 182.1 | | `matmul_rate_bf16_r12288` | 7880.9 |
| `matmul_bf16_k1024` | 27.9 | | `matmul_rate_bf16_r16384` | 10502.4 |
| `matmul_fp8_k1024` | 27.8 | | `count_nonzero_f512` | 45.1 |
| `matmul_rate_bf16` | 240.0 | | `count_nonzero_f2048` | 115.6 |
| `matmul_rate_fp8` | 239.8 | | `count_nonzero_f8192` | 398.4 |

Multi-core probe: time per execution of the slowest core, host clock, 100 executions per core.

| Case | 1 core | 2 | 4 | 16 (one per chip) | 64 |
|---|---:|---:|---:|---:|---:|
| `stream_1g_grid1` | 2.639 ms | 2.643 ms | 2.643 ms | 2.651 ms | 2.683 ms |
| `stream_1g_griddefault` | 1.619 ms | 1.627 ms | 1.627 ms | 1.631 ms | 1.699 ms |
| `matmul_rate_bf16_long_grid1` | 10.559 ms | 10.565 ms | 10.569 ms | 10.581 ms | 10.608 ms |
| `matmul_rate_bf16_long_griddefault` | 10.570 ms | 10.577 ms | 10.583 ms | 10.602 ms | 10.623 ms |

Collectives: bus bandwidth in GB/s reported by `nccom-test` (BF16, 20 iterations after 5 warm-up).

| Collective | Ranks | 8 MiB | 128 MiB | 512 MiB | smallest size, µs |
|---|---:|---:|---:|---:|---:|
| `all_gather` | 4 | 177 | 187 | 108 | 5.8 |
| `all_gather` | 8 | 110 | 130 | 121 | 7.2 |
| `all_gather` | 16 | 115 | 170 | 175 | 10.6 |
| `all_gather` | 32 | 67 | 176 | 188 | 13.8 |
| `all_gather` | 64 | 121 | 275 | 364 | 20.6 |
| `all_reduce` | 4 | 178 | 187 | 119 | 7.5 |
| `all_reduce` | 8 | 104 | 111 | 107 | 7.5 |
| `all_reduce` | 16 | 115 | 198 | 200 | 8.2 |
| `all_reduce` | 32 | 79 | 192 | 201 | 9.2 |
| `all_reduce` | 64 | 106 | 281 | 320 | 9.8 |
| `all_to_all` | 4 | 87 | 86 | 88 | 5.8 |
| `all_to_all` | 8 | 37 | 42 | 40 | 7.2 |
| `all_to_all` | 16 | 26 | 24 | 24 | 13.2 |
| `all_to_all` | 32 | 25 | 23 | 23 | 18.8 |
| `all_to_all` | 64 | 22 | 21 | 21 | 30.9 |
| `reduce_scatter` | 4 | 140 | 123 | 85 | 8.2 |
| `reduce_scatter` | 8 | 85 | 94 | 95 | 11.4 |
| `reduce_scatter` | 16 | 93 | 184 | 189 | 11.4 |
| `reduce_scatter` | 32 | 68 | 184 | 195 | 12.0 |
| `reduce_scatter` | 64 | 92 | 251 | 269 | 14.6 |

## Known issues

- The time of a case includes the fixed cost of one kernel launch on the device, about 16 µs (`copy_f512`). Compare cases with each other, or subtract it.
- `workshop.py cores` times each core with the host clock. With executions shorter than about a millisecond, 64 host threads that launch one after the other set the time instead of the device; the probe therefore uses the `*_long_*` and `stream_1g_*` cases, which take several milliseconds each.
- A kernel unrolled into a very long instruction stream gets slower per instruction: `matmul_rate_bf16_r9472` runs at 0.218 µs per matmul and `r9536` at 0.642 µs. Above that count the compiler attaches a semaphore wait on the previous matmul to every matmul instruction (visible in the `neuron-explorer` instruction operands), so the matmuls no longer overlap. The boundary is set by the number of instructions: with 128 or 256 moving columns it sits between 9216 and 9728 as well. ScalarE shows the same boundary: `act_sequence` with relu on [128, 512] takes 0.333 µs per instruction at 9472 and 0.664 µs at 9536 (`act_rate` in `sweeps.py`).
- `nccom-test` reports a failure for message sizes that the rank count does not divide; `summarize.py` drops those sizes.
- The numbers are for this compiler and runtime. A newer `neuronx-cc` can schedule the same kernel differently.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Container | Host packages | Result | Verified in |
|---|---|---|---|---|---|---|---|
| 2026-12-21 | 2.33.0 (image), `aws-neuronx-tools` 2.34.29 (host) | trn2.48xlarge, 1 node, Capacity Block | EC2 | `pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04` (`sha256:b9a9015b75a0…`) with `nrtpy` 2.36.47 | `aws-neuronx-runtime-lib` 2.36.8, `aws-neuronx-dkms` 2.32.6 | 102/102 cases match NumPy, probe on 1-64 cores, 20 collective sweeps | this PR |
