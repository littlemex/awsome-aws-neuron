# GRPO with Hugging Face TRL on AWS Trainium

[TRL](https://github.com/huggingface/trl)'s `GRPOTrainer` on the native PyTorch `neuron` device of the Neuron SDK ([TorchNeuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/frameworks/torch/index.html), in public beta in Neuron SDK 2.34), with generation by `transformers` (`use_vllm=False`). Hugging Face Accelerate places the model on Trainium when `ACCELERATE_TORCH_DEVICE=neuron` is set, and `model_init_kwargs={"device_map": None}` keeps the whole model on that one NeuronCore; nothing else in TRL is changed.

It is a smoke test, not a training recipe: the Job runs two steps of four completions of 32 tokens.

| File | Purpose |
|---|---|
| `grpo_trl.py` | Builds a TRL dataset from the parquet file and runs `GRPOTrainer`, optionally pushing its logged metrics to a Pushgateway |
| `prepare_gsm8k.py` | Builds `{messages, label}` parquet files from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (MIT) |
| `requirements.txt` | TRL and its dependencies, pinned, installed on top of the Neuron PyTorch container |
| `run.sh` | Runs the Job on the current `kubectl` context and writes the result file |
| `kubernetes/grpo-trl-job.yaml` | A Job that installs the packages, prepares the data, downloads [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0) at a pinned revision, and runs the trainer |

## Prerequisites

- An Amazon EKS cluster with a Trainium node group, for example from [`architectures/amazon-eks`](../../../architectures/amazon-eks/), and `kubectl` pointing at it.
- The node group advertises the `aws.amazon.com/neuron` resource (Neuron device plugin); the Job requests one device and tolerates an `aws.amazon.com/neuron` `NoSchedule` taint.
- The pod downloads packages, the model and the dataset, so it needs outbound access to PyPI and the Hugging Face Hub.
- With no Trainium node (outside a Capacity Block window, or after a Spot interruption) the pod stays `Pending` and `run.sh` ends as not passed at its timeout; look at `kubectl describe pod -l job-name=grpo-trl`.
- Optional: [`observability/neuron-observer`](../../../observability/neuron-observer/) for the RL dashboard.

## Run on Amazon EKS

`run.sh` creates the ConfigMap with the scripts, starts the Job on the current `kubectl` context, waits for it, and writes `grpo-trl-result.json` and the full pod log to `$RESULT_DIR`. It exits 0 only when the run passed (see [`examples/common`](../../common/) for every field). `RESULT_DIR` defaults to `~/awsome-aws-neuron-results`; keep it outside the checkout, because `run.sh` refuses to run on uncommitted changes.

```bash
export RESULT_DIR=$HOME/awsome-aws-neuron-results
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/examples/training/trl
./run.sh
```

The result file ends with the example's checks, `device_is_neuron`, `all_steps_ran`, `gradient_nonzero`, `weights_moved` and `scripts_match_checkout`, and `"passed": true`. The pod log shows the device the trainer chose, one dictionary of metrics per step, and a final line. Example output; the numbers differ from run to run:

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
| `--lr` | `1e-6` | Learning rate |
| `--max-completion-len` | 32 | Training completion length (`max_completion_length`) |
| `--eval-data` | (none) | Parquet of `{messages, label}` rows for a greedy before/after GSM8K accuracy check, rendered with `apply_chat_template(..., tokenize=False, add_generation_prompt=True, enable_thinking=False)`, the same call that pre-renders `--data`'s training prompts (so GRPOTrainer sees an already-formatted string, not a message list to template itself); `enable_thinking=False` inserts an already-closed `<think></think>`, since a thinking response often runs out of `--max-completion-len` before an answer, giving zero reward |
| `--eval-n` | 100 | Rows of `--eval-data` to use, from the start |
| `--eval-max-new` | 256 | Generation length for the evaluation |
| `--eval-max-prompt-len` | 256 | Padded prompt length for the evaluation; every row pads (left) to this length and generates exactly `--eval-max-new` tokens, so Neuron compiles the generation graph once instead of once per distinct prompt length |
| `--train-rows` | 8 | Rows of `--data` to train on, from the start. The smoke test's default of 8 keeps a single run under a minute, but with `--group` 4 that is only 2 distinct questions repeated every step - a learning run needs many more rows, or every group sees the same few questions over and over and the reward has no variance to learn from |
| `--push-url` | `$RL_PUSHGATEWAY_URL` | Pushgateway base URL; when set, every logged step is pushed as `rl_*` gauges |
| `--run` | `$RL_RUN` or `grpo-trl` | Value of the `run` label of the pushed metrics |
| `--out` | `/tmp/trl-out` | Trainer output directory |
| `--result-file` | `$RL_RESULT_FILE` | When set, the device, the per-step metrics, the evaluation (when `--eval-data` is set) and the checks are written there as JSON; the Job sets it |

The Job wraps the smoke-test settings in `TRAIN_STEPS`, `LEARNING_RATE`, `MAX_COMPLETION_LEN`, `REWARD`, `EVAL_N`,
`EVAL_MAX_NEW` and `TRAIN_ROWS` environment variables (Issue #37), which `run.sh` passes through when set, so the
same Job runs a learning run instead - `TRAIN_ROWS` has to be raised too, or every step trains on the same `--group`
rows the smoke test uses:

```bash
TRAIN_STEPS=200 LEARNING_RATE=3e-6 REWARD=gsm8k EVAL_N=100 TRAIN_ROWS=7473 ./run.sh
```

To watch the run on the "RL (GRPO) on Trainium" dashboard of [`observability/neuron-observer`](../../../observability/neuron-observer/), start the Job with the Pushgateway's address:

```bash
RL_PUSHGATEWAY_URL=http://pushgateway.in-cluster-monitoring.svc:9091 ./run.sh
```

## Remove

`run.sh` deletes the Job and the ConfigMap when it ends. With `KEEP=1 ./run.sh` it keeps them for inspection; remove them afterwards with:

```bash
kubectl delete job grpo-trl
kubectl delete configmap grpo-trl-scripts
```

## Known limits

- TRL 1.20.0 loads a model given by path with `device_map="auto"` on any device other than the CPU or MPS ([`create_model_from_path`](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/utils.py#L1445-L1446)). On a trn2.3xlarge that spreads the model over all four logical NeuronCores, and gradient clipping across them fails with `NRT Execution error occurred on Neuron for operation=aten::_foreach_mul_.Tensor` (with `foreach=False`, the same error names `aten::mul_.Tensor`). The script sets `device_map=None`, which keeps the model on one NeuronCore.
- vLLM generation (`use_vllm=True`) was not tried in this example.
- The first step compiles every graph and dominates a short run.
- `gradient_nonzero` can fail on a real learning run without anything being wrong, for the same reason as in `grpo-miles`: GRPO's advantage is the reward normalized within its own group of completions, so a step whose group all got the same reward has zero advantage and an exactly-zero gradient by construction. The `LEARNING_RATE=3e-6` run above had this on 96 of its 200 steps; `passed` stays strict about it rather than special-casing it, so a result with only this check false is a normal GRPO run, not a broken one.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Container | Result | Verified in |
|---|---|---|---|---|---|---|
| 2026-12-14 | 2.34.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:b348b5ff5df6…`) | 2 steps with transformers' default optimizer (`adamw_torch_fused`), grad norm 22.50 and 22.87, weights updated, 5 minutes | #3 |
| 2026-12-14 | 2.34.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:b348b5ff5df6…`) | 2 steps with transformers' default optimizer (`adamw_torch_fused`), grad norm 22.50 and 22.87, weights updated, 5 minutes, pinned inputs | #17 |
| 2026-12-23 | 2.34.0 | trn2.3xlarge, 1 node, Capacity Block | Amazon EKS 1.36 | `torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (`sha256:b348b5ff5df6…`) | `TRAIN_STEPS=200 LEARNING_RATE=3e-6 EVAL_N=100 TRAIN_ROWS=7473`: GSM8K accuracy 51/100 before training to 49/100 after (greedy), weights_moved true, 5h28m | #26, #37 |

Unlike `grpo-miles` (3e-6 destabilizes a 150+ rollout run there, see that example's README), this one 3e-6 run did not collapse - it stayed flat instead. A lower-learning-rate replicate is needed before concluding whether TRL's useful learning rate range differs from miles'.
