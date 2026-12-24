# GRPO with verl on AWS Trainium

Both examples below run the same [verl](https://github.com/verl-project/verl) GRPO smoke test through the
[verl-hardware-plugin](https://github.com/verl-project/verl-hardware-plugin) Neuron backend (TorchTitan Neuron for
training, vLLM Neuron for rollout, `neuron_nixl` for weight sync); the only difference is whether the trainer and
the rollout share one node's Neuron device or each get a whole device and EFA interface of their own node. Start
with `colocated`; its README covers the plugin's registries and the example's files in full, and `disaggregated`'s
README only lists what differs.

| | `colocated` | `disaggregated` |
|---|---|---|
| Nodes | 1 | 2 |
| Trainer and rollout | Share the one node's four logical NeuronCores | Each on its own node's own Neuron device |
| Weight sync | NIXL/LIBFABRIC, same host | NIXL/LIBFABRIC, across the two nodes' EFA interfaces |
| Instance | trn2.3xlarge | trn2.48xlarge x2 |
