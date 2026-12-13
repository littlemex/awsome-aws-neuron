# GRPO with Hugging Face TRL on AWS Trainium

[TRL](https://github.com/huggingface/trl)'s `GRPOTrainer` on the native PyTorch `neuron` device of the Neuron SDK, with generation by `transformers` (`use_vllm=False`). Hugging Face Accelerate places the model on Trainium when `ACCELERATE_TORCH_DEVICE=neuron` is set, and `model_init_kwargs={"device_map": None}` keeps the whole model on that one NeuronCore; nothing else in TRL is changed.

It is a smoke test, not a training recipe: the Job runs two steps of four completions of 32 tokens.

| File | Purpose |
|---|---|
| `grpo_trl.py` | Builds a TRL dataset from the parquet file and runs `GRPOTrainer`, optionally pushing its logged metrics to a Pushgateway |
| `prepare_gsm8k.py` | Builds `{messages, label}` parquet files from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT) |
| `requirements.txt` | TRL and its dependencies, pinned, installed on top of the Neuron PyTorch container |
| `kubernetes/grpo-trl-job.yaml` | A Job that installs the packages, prepares the data, downloads [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) at a pinned revision, and runs the trainer |

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- Optional: [`observability/neuron-observer`](../../../observability/neuron-observer/) for the RL dashboard.

## Run on Amazon EKS

```bash
kubectl create configmap grpo-trl-scripts \
  --from-file=grpo_trl.py --from-file=prepare_gsm8k.py --from-file=requirements.txt
kubectl apply -f kubernetes/grpo-trl-job.yaml
kubectl wait --for=condition=complete job/grpo-trl --timeout=60m
kubectl logs job/grpo-trl | grep -E "^\[|'loss'"
```

The log shows the device the trainer chose, one dictionary of metrics per step, and a final line:

```text
[INFO] trainer device: neuron model device: neuron:0
{'loss': '-5.96e-08', 'grad_norm': '22.5', 'learning_rate': '1e-06', 'num_tokens': '464', ...
{'loss': '-2.086e-07', 'grad_norm': '22.87', 'learning_rate': '5e-07', 'num_tokens': '916', ...
[DONE] TRL GRPOTrainer finished 2 steps on neuron:0
```

## Options

| Option | Default | Meaning |
|---|---|---|
| `--steps` | 1 | Trainer steps (`max_steps`) |
| `--group` | 2 | Completions per prompt (`num_generations`), also the per-device batch size; the Job uses 4 |
| `--reward` | `gsm8k` | `gsm8k` (boxed answer equals the label) or `digits` (share of digit characters, a smoke-test reward that gives a non-zero advantage) |
| `--push-url` | `$RL_PUSHGATEWAY_URL` | Pushgateway base URL; when set, every logged step is pushed as `rl_*` gauges |
| `--run` | `$RL_RUN` or `grpo-trl` | Value of the `run` label of the pushed metrics |

To watch the run on the "RL (GRPO) on Trainium" dashboard of [`observability/neuron-observer`](../../../observability/neuron-observer/), start the Job with the Pushgateway's address:

```bash
kubectl set env --local -f kubernetes/grpo-trl-job.yaml \
  RL_PUSHGATEWAY_URL=http://pushgateway.in-cluster-monitoring.svc:9091 -o yaml | kubectl apply -f -
```

## Remove

```bash
kubectl delete job grpo-trl
kubectl delete configmap grpo-trl-scripts
```

## Known limits

- TRL loads a model given by path with `device_map="auto"` on any device other than the CPU. On a trn2.3xlarge that spreads the model over all four logical NeuronCores, and gradient clipping across them fails at execution (`aten::_foreach_mul_.Tensor`, or `aten::mul_.Tensor` with `foreach=False`). The script sets `device_map=None`, which keeps the model on one NeuronCore.
- vLLM generation (`use_vllm=True`) is not used: TRL's vLLM integration expects a CUDA vLLM server or colocated engine.
- The first step compiles every graph and dominates a short run.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Container | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-13 | 2.34.0 | trn2.3xlarge, 1 device, Capacity Block | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` | 2 steps with transformers' default optimizer (`adamw_torch_fused`), grad norm 22.5 and 22.87 | #3 |
