# NKI roofline micro-benchmark for one logical NeuronCore

This benchmark measures, on one logical NeuronCore (LNC=2, two NeuronCore-v3) of a `trn2.48xlarge`, how long the basic pieces of a decode step take when each is written directly in [NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/index.html): one DMA stream, one matmul, one activation, one element-wise pass, two of them together, and a whole MoE expert built from them. Each number is the device time that `neuron-explorer` reports for a NEFF that contains that piece and a small fixed part every case shares (a memset and the output DMA, measured alone as `nop`). The numbers are meant to be put side by side with the per-engine bounds of the roofline, `T ≥ max(FLOPs / peak, bytes / bandwidth)` taken for each engine, and with each other.

The kernels compute nothing useful: inputs are constants or random bytes and outputs are not checked. Only the time is measured. They are probes for the hardware, not operator implementations, and are not meant to be used in a model.

## What is measured

Every case runs with `NEURON_LOGICAL_NC_CONFIG=2` (one logical core = two NeuronCore-v3) and a grid of 2, so each physical core does the same work. The cases are listed in [`bench.py`](./bench.py) (`python3 bench.py cases`).

| Group | Cases | Kernel | What it isolates |
|---|---|---|---|
| Fixed part | `nop` | `primitives.py`, `PRIM=nop` | The memset and output DMA every case has; `net_us` in the result is a case's time minus this |
| DMA | `dma_s{512,2048,8192}_q{1,2}` | `primitives.py`, `PRIM=dma` | HBM → SBUF copy of 32 MiB per physical core, in blocks of S bytes per partition, triggered from one or two queues |
| TensorE | `mm_{bf16,fp8}_tb{1,128}_c{128,512}` | `PRIM=mm` | 512 matmuls with the stationary operand `[128, TB]` and a moving operand of COLS columns already in SBUF |
| ScalarE | `act_{relu,silu,gelu,exp,square}_sbuf`, `act_relu_psum` | `PRIM=act` | 256 activations over `[128, 512]`, read from SBUF or PSUM |
| VectorE | `vec_{fp32,bf16}` | `PRIM=vec` | 256 element-wise multiplies over `[128, 2048]` |
| Hand-over | `fuse_{fused,hbm}_tb128` | `PRIM=fuse` | matmul then ReLU, with ScalarE reading PSUM directly or with the result going PSUM → SBUF → HBM → SBUF first |
| Overlap | `par_{mm,act,both}` | `PRIM=par` | TensorE and ScalarE work with no data between them, alone and in one kernel |
| Element-wise layers | `rms_{fp32,bf16}_tb128`, `rgate_{tok,ch}_fp32_tb{1,128}`, `rgate_ch_fused_fp32_tb1` | `PRIM=rms`, `PRIM=rgate` | RMSNorm and a residual gate `a·x + b·h` over H = 8192, with the tokens on the partitions (`tok`) or the channels on the partitions (`ch`); `fused` does `b·h + t` in one instruction |
| Expert | `expert_*` | `expert.py` | One routed expert at decode shapes (H 8192, FP8 weights streamed from HBM): ReLU² with I = 4096, SwiGLU with I = 4096 and 2816, for 1 and 128 tokens; probes without weight DMA (`noload`) and with matmuls that stream 2 columns (`thin`); a `tuned` variant (one DMA queue, the square per 512-column chunk, 8 KiB up-weight DMAs, 4 down blocks per DMA) |

[`kernels/expert.py`](./kernels/expert.py) is adapted from the MoE kernel of [Merlin](https://github.com/uw-syfi/merlin) (`merlin/serving/ergo/neuron/ops/moe_ffn_nki.py`, Apache-2.0) and keeps its layout: tokens on the partitions, the weights as the moving operand, 8-deep weight rings in SBUF. It is simplified for timing (static offsets, one expert, no scales) and stays under the Apache License 2.0, as its header says; the rest of this directory is MIT-0 like the repository.

## Prerequisites

- A `trn2.48xlarge` (16 Trainium2 chips) with the Neuron driver and `aws-neuronx-tools` installed on the host, for example the Deep Learning AMI Neuron (Ubuntu 24.04). `run.sh` uses `/opt/aws/neuron/bin/neuron-explorer` and `neuron-ls` from the host.
- Docker, and a user that can run it and open `/dev/neuron*`.
- About 10 GB of disk for the image and 2 GB under `WORK_DIR`.

The NEFFs are compiled in the public Neuron image `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04`, pinned by digest in `run.sh`, which carries `nki` 0.7.0 and `neuronx-cc` 2.28. Compilation does not need a Neuron device; profiling runs on the host.

## Run

```bash
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron
micro-benchmarks/nki-roofline/run.sh
```

`run.sh` builds every case (8 at a time), profiles every NEFF in three runs one after the other (in each run, one capture per chip at a time, on the first logical core of the chip), and writes `nki-roofline-result.json` to `RESULT_DIR` (default `~/awsome-aws-neuron-results`). It takes about 3 minutes and exits 0 only when every case was measured three times and every check holds. Optional environment variables: `RESULT_DIR`, `WORK_DIR` (an absolute path that `run.sh` creates and deletes at the next start, default `/tmp/nki-roofline-$USER`), `BUILD_JOBS` (default 8), and `ALLOW_DIRTY=1` to run with uncommitted changes in this directory (the result then records `tree_clean: false`).

The result file holds the commit, the instance type, the image digest, the package versions of the image and the host, the device time of every case (`results_us`: median `us` and `spread_us` of the three runs, `net_us` after subtracting `nop`, and the HBM read bandwidth where there is HBM traffic), and the checks. `passed` also requires every build to succeed and the instance to be a `trn2` type. The per-engine busy intervals of every capture, for timeline plots, stay in `WORK_DIR/run<k>/<case>/compact.json`.

## Checks

Each check is one statement of the results below. Where a check compares two cases, it asks for a 5 % margin, so that run-to-run spread alone cannot pass it. `expected_instruction_and_byte_counts` first confirms that the work was not optimised away: the matmul cases issue the expected number of matmuls and the DMA cases read the expected 64 MiB.

| Check | Statement |
|---|---|
| `dma_8KiB_blocks_reach_80pct_of_725GBps` | Large DMA blocks reach at least 80 % of 725 GB/s, the chip's 2.9 TB/s of HBM ([Trainium2](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)) split evenly over its 4 logical cores; the other cores are idle here, so this is a reference, not a measured share |
| `dma_512B_blocks_4x_slower_than_8KiB_on_1_queue`, `dma_second_queue_helps_small_blocks` | Small blocks are limited by a fixed cost per DMA, which a second trigger queue overlaps |
| `matmul_one_moving_column_per_cycle_within_10pct`, `matmul_time_independent_of_tokens` | Going from 128 to 512 moving columns adds one TensorE cycle (2.4 GHz, [NeuronCore-v3](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/neuron-core-v3.html)) per column and matmul, and the time does not change between 1 and 128 stationary columns |
| `matmul_fp8_not_faster_than_bf16_at_these_shapes` | At these shapes FP8 moving data is not faster than BF16 |
| `activation_cost_independent_of_function` | ReLU, SiLU, GELU, exp and square cost the same on ScalarE |
| `vector_bf16_faster_than_fp32` | VectorE processes BF16 faster than FP32 |
| `fused_psum_read_beats_hbm_round_trip` | Reading PSUM directly is faster than a round trip through HBM |
| `tensor_and_scalar_engines_overlap` | Independent TensorE and ScalarE work runs in parallel |
| `rgate_channels_on_partitions_faster_at_1_token` | For one token, an element-wise layer with the channels on the partitions is at least 5 × faster than with the token on the partitions |
| `expert_relu2_faster_than_swiglu_same_width`, `expert_tuned_faster_than_default` | The ReLU² expert is faster than SwiGLU of the same width, and the tuned DMA schedule is faster than the default |

## Results

Median of three captures, device time in microseconds, from the run of the Verified environment row below.

| Case | µs | | Case | µs |
|---|---:|---|---|---:|
| `nop` | 3.0 | | `act_relu_sbuf` / `act_silu_sbuf` | 88.4 / 88.4 |
| `dma_s512_q1` | 483.1 | | `act_relu_psum` | 84.3 |
| `dma_s512_q2` | 248.9 | | `vec_fp32` | 302.5 |
| `dma_s2048_q1` | 125.5 | | `vec_bf16` | 166.8 |
| `dma_s8192_q1` | 106.6 | | `fuse_fused_tb128` | 24.7 |
| `dma_s8192_q2` (629 GB/s) | 106.7 | | `fuse_hbm_tb128` | 30.6 |
| `mm_fp8_tb1_c128` | 34.8 | | `par_mm` / `par_act` / `par_both` | 61.2 / 88.3 / 90.0 |
| `mm_fp8_tb1_c512` | 117.4 | | `rms_fp32_tb128` / `rms_bf16_tb128` | 136.6 / 130.6 |
| `mm_fp8_tb128_c512` | 117.3 | | `rgate_tok_fp32_tb1` / `tb128` | 453.8 / 456.0 |
| `mm_bf16_tb128_c512` | 117.6 | | `rgate_ch_fp32_tb1` / `tb128` | 13.9 / 453.4 |
| `expert_relu2_i4096_tb1` / `tb128` | 148.5 / 175.2 | | `rgate_ch_fused_fp32_tb1` | 11.7 |
| `expert_swiglu_i4096_tb1` / `tb128` | 202.9 / 214.0 | | `expert_relu2_i4096_tb128_noload` / `thin` | 145.7 / 153.8 |
| `expert_swiglu_i2816_tb1` / `tb128` | 149.7 / 161.7 | | `expert_relu2_i4096_tb1_tuned` / `tb128_tuned` | 138.6 / 158.2 |

What the numbers say, in short:

- A DMA has a fixed cost of about 0.94 µs on its queue, whatever its size. With one queue, halving the block from 512 B to 256 B doubles the time, and at 2 KiB the time is still 18 % above the 8 KiB one; a second queue halves the small-block time. At 8 KiB one logical core reaches 629 GB/s, 87 % of 725 GB/s.
- A matmul takes about one cycle per moving column: from 128 to 512 columns the time grows by 82.6 µs for 512 matmuls, against 81.9 µs at one column per 2.4 GHz cycle. It is the same for 1 or 128 stationary columns. At decode, where the weights are the moving operand, TensorE time follows the weight columns and not the batch.
- ScalarE costs the same for every activation function; the choice between ReLU² and SwiGLU is not decided by the function but by the number of weight matrices (2 against 3) that have to be streamed.
- An element-wise layer laid out with one token on the partitions uses 1 of 128 lanes: `rgate_tok_fp32_tb1` and `tb128` take the same 454 µs. With the channels on the partitions the one-token case takes 13.9 µs, and 11.7 µs when `b·h + t` is one instruction.
- The expert at decode is limited by TensorE and the weight stream together. Its matmuls stream 262,144 weight columns per physical core, at least 109 µs at one column per cycle, and its 64 MiB of weights need at least 93 µs at 725 GB/s. Without weight DMA (`noload`) the 128-token ReLU² expert takes 145.7 µs, with only the DMA side (`thin`) 153.8 µs, and both together 175.2 µs; the tuned DMA schedule, which closes a gap in the weight stream, brings it to 158.2 µs.

## Known issues

- `neuron-explorer` records the instruction timeline of one physical core of the logical core; the device time covers both.
- Weight DMAs are triggered from the SP (`sync`) and ScalarE queues only; issuing them from GpSimd failed with this compiler.
- The numbers are for this compiler and runtime. A newer `neuronx-cc` can schedule the same kernel differently; run it again and compare `results_us`.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Container | Host packages | Result | Verified in |
|---|---|---|---|---|---|---|---|
| 2026-12-20 | 2.33.0 (image), `aws-neuronx-tools` 2.34.29 (host) | trn2.48xlarge, 1 node, Capacity Block | EC2 | `pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04` (`sha256:b9a9015b75a0…`) | `aws-neuronx-runtime-lib` 2.36.8, `aws-neuronx-dkms` 2.32.6 | 45 cases × 3 runs, 15 checks true, 2.5 minutes | #39 |
