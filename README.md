# AWS Neuron: Reference Architectures & Examples <!-- omit from toc -->

This is not an official AWS project. It is not affiliated with or endorsed
by [awslabs](https://github.com/awslabs) or
[awslabs/awsome-distributed-ai](https://github.com/awslabs/awsome-distributed-ai).
It is derived from `awslabs/awsome-distributed-ai` at commit
[`0da8f9a`](https://github.com/awslabs/awsome-distributed-ai/commit/0da8f9a13de7db18e8ac94637067097a58f0d8df)
(MIT-0 licensed), adapted to AWS Trainium and Inferentia (the AWS Neuron
SDK) instead of NVIDIA GPUs.

This repository holds reference architectures and runnable examples for
distributed training, inference, and monitoring on AWS Trainium and AWS
Inferentia, across [Amazon Elastic Kubernetes Service (Amazon
EKS)](https://docs.aws.amazon.com/eks/latest/userguide/getting-started-console.html),
[Amazon SageMaker HyperPod](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod.html)
(EKS or Slurm orchestration), [AWS Parallel Computing Service (AWS
PCS)](https://aws.amazon.com/pcs/), and [AWS
ParallelCluster](https://docs.aws.amazon.com/parallelcluster/latest/ug/what-is-aws-parallelcluster.html).

Content generic enough to apply unchanged to an NVIDIA GPU cluster (a plain
VPC template, a generic Prometheus/Grafana stack, a generic healthcheck)
belongs in, and is linked from here to,
[awslabs/awsome-distributed-ai](https://github.com/awslabs/awsome-distributed-ai)
rather than copied. This repository only carries the Neuron-specific delta.
It does not host model definitions or operator implementations — model
ports belong upstream (for example in vLLM or a Neuron plugin); see
[docs/model-support-policy.md](./docs/model-support-policy.md).

## Status

This repository is in an early, skeleton stage. The table below reflects
what actually exists today — not what is planned.

| Area | Status |
| --- | --- |
| `architectures/amazon-eks` — single-node Amazon EKS cluster with a Trainium (`trn2.3xlarge`) node group, Capacity Block and Spot variants | In progress |
| `architectures/` — SageMaker HyperPod (EKS/Slurm), AWS PCS, AWS ParallelCluster | Planned |
| [`examples/training/`](./examples/training) — GRPO examples for plain PyTorch, TRL, miles, AReaL, SkyRL and verl on one trn2.3xlarge | In progress |
| `examples/inference/` | Planned |
| [`examples/use-cases/fp8-training-precision`](./examples/use-cases/fp8-training-precision) — FSDP2 training precision (BF16, FP32-master, torchao `Float8Linear`/`MXFP8Linear`) on one trn2.48xlarge chip | In progress |
| [`examples/use-cases/rl-weight-sync-on-trainium`](./examples/use-cases/rl-weight-sync-on-trainium) — real-hardware check of miles' own NIXL weight-sync transport (LIBFABRIC / UCX TCP / UCX SRD) on two trn2.48xlarge over EFA | In progress |
| [`examples/use-cases/strided-device-copy`](./examples/use-cases/strided-device-copy) — does a strided device-to-device `copy_` (a fused-QKV column-range write) land the right values under the normal torch-neuronx SDK runtime, on one trn2.48xlarge chip | In progress |
| [`examples/use-cases/recurrent-layer-backward`](./examples/use-cases/recurrent-layer-backward) — does a hybrid model's recurrent-layer backward (Mamba2 SSD chunked scan, Gated DeltaNet chunk and recurrent scans) compile and converge, via plain PyTorch autograd, on one trn2.48xlarge chip | In progress |
| [`micro-benchmarks/nki-roofline`](./micro-benchmarks/nki-roofline) — device time of DMA, matmul, activation, element-wise and MoE expert NKI kernels on one NeuronCore of a trn2.48xlarge | In progress |
| [`micro-benchmarks/nki-workshop`](./micro-benchmarks/nki-workshop) — NKI kernels checked against NumPy on a trn2.48xlarge, from one operation to fused kernels, an MoE expert and attention, plus a multi-core probe and an `nccom-test` collectives sweep | In progress |
| [`micro-benchmarks/merlin-ergo-moe-prefill`](./micro-benchmarks/merlin-ergo-moe-prefill) — A/B timing and bitwise check of merlin's Ergo prefill MoE NKI kernel at two merlin commits, on one logical NeuronCore of a trn2.3xlarge (EKS Job) | In progress |
| [`micro-benchmarks/nccom-tests`](./micro-benchmarks/nccom-tests) — two-node EFA collective test (`nccom-test`) on two `trn2.48xlarge` | In progress |
| [`micro-benchmarks/nixl-weight-transfer`](./micro-benchmarks/nixl-weight-transfer) — nixl RDMA weight-sync transfer over EFA on two trn2.48xlarge nodes: all 16 devices in parallel, and batched vs. per-tensor transfer of a ~400-tensor set | In progress |
| `validation/` | Planned |
| [`observability/neuron-observer`](./observability/neuron-observer) — Neuron Observer metrics in Prometheus and Grafana on Amazon EKS | In progress |
| [`docs/nki-optimization-lessons.md`](./docs/nki-optimization-lessons.md) — pitfalls from a real-hardware NKI optimization session on Trainium2, with a machine-readable record per lesson under [`docs/nki-lessons/`](./docs/nki-lessons/) and the [`neuron-nki-pitfalls`](./skills/neuron-nki-pitfalls/SKILL.md) skill | Exists today |

## Repository Layout

```text
├── architectures/               # Cluster reference architectures (CloudFormation, Terraform)
├── examples/                    # Runnable training, inference, and use-case examples
│   ├── training/                 #   framework-centric training examples
│   ├── inference/                 #   framework-centric inference/serving examples
│   └── use-cases/                 #   model- or application-specific examples
├── validation/                  # Environment and cluster health validation tools
├── observability/                # Monitoring, metrics exporters, and profiling
├── micro-benchmarks/             # Collective-communication and kernel-level micro-benchmarks
├── docs/                         # Cross-cutting documentation
└── skills/                       # Agent skills that serve this repository's own docs/examples
```

See [docs/README.md](./docs/README.md) for the planned layout in more
detail, and [AGENTS.md](./AGENTS.md) for the placement rules used when
deciding where new content goes.

## Architectures

| Name | Category | Usage |
| --- | --- | --- |
| [`amazon-eks`](./architectures/amazon-eks) | Compute | Single-node Amazon EKS cluster with a Trainium node group (Capacity Block or Spot) |

Additional architectures (SageMaker HyperPod EKS/Slurm, AWS PCS, AWS
ParallelCluster) are planned; see [Status](#status).

## Examples

Planned. Examples will be organized the same way as in
`awslabs/awsome-distributed-ai`:

- **`examples/training/`** and **`examples/inference/`** are
  *framework-centric*: the training or inference engine is the subject
  (e.g. `training/nxd-training/`, `inference/vllm/`).
- **`examples/use-cases/`** is *use-case-centric*: a specific model or task
  is the subject and the framework is incidental.

## Validation and Observability

Planned. Environment and cluster health validation for Neuron nodes will
live under `validation/`; monitoring stacks and Neuron device metrics
exporters will live under `observability/`.

## Micro-benchmarks

Collective-communication and kernel-level micro-benchmarks for
Trainium/Inferentia live under `micro-benchmarks/`.

| Name | Category | Usage |
| --- | --- | --- |
| [`nccom-tests`](./micro-benchmarks/nccom-tests) | Collective communication | Two-node `nccom-test` collective over EFA on two `trn2.48xlarge` nodes ([Issue #20](https://github.com/littlemex/awsome-aws-neuron/issues/20) step 6) |

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md) for the contribution process and
[AGENTS.md](./AGENTS.md) for repository conventions, including the rule
that generic (non-Neuron-specific) content belongs in
`awslabs/awsome-distributed-ai` rather than here.

## License

This project is licensed under the [MIT-0](./LICENSE) license.
