# Amazon EKS with AWS Trainium node groups

This architecture builds an Amazon EKS cluster with AWS CloudFormation and adds AWS Trainium managed node groups to it, on a Capacity Block for ML, on Spot, or on On-Demand capacity. Each node group stack installs the Neuron device plugin and succeeds only once every node advertises its Neuron devices to Kubernetes.

The VPC and the cluster are not defined here. They are the [amazon-eks templates of awslabs/awsome-distributed-ai](https://github.com/awslabs/awsome-distributed-ai/tree/0da8f9a13de7db18e8ac94637067097a58f0d8df/architectures/amazon-eks), fetched at a pinned commit and checked against pinned SHA-256 digests. Only the Trainium node group is Neuron specific and lives in this directory.

| File | Purpose |
|---|---|
| `0.deploy-cluster.sh` | Fetches the upstream `eks-cluster-prerequisites.yaml` and `eks-cluster.yaml` at the pinned commit, verifies their digests, and deploys them as the stacks `<cluster>-vpc` and `<cluster>` |
| `assets/harden-eks-cluster.py` | Edits the fetched `eks-cluster.yaml`: NetworkPolicy on in the VPC CNI, and a launch template with IMDS hop limit 1 for the system nodes |
| `assets/eks-add-neuron-nodegroup.yaml` | One Trainium managed node group of one capacity type, with the Neuron device plugin installed and verified |
| `1.add-neuron-nodegroup.sh` | Deploys `eks-add-neuron-nodegroup.yaml` as the stack `<cluster>-<node group>`, reading the subnet and node role from the two stacks above |

## How the node group stack works

The template follows the GPU node group of awsome-distributed-ai (`eks-add-gpu-nodegroup.yaml`): a launch template, a managed node group, and a bootstrap that runs in AWS CodeBuild, started by a Lambda-backed custom resource, and answers CloudFormation itself. The Neuron-specific parts are:

- The node group uses the `AL2023_x86_64_NEURON` AMI type, a 200 GiB gp3 root volume (Neuron container images are 8 to 13 GB), and the taint `aws.amazon.com/neuron=true:NoSchedule`.
- `CapacityType` selects the capacity. `CAPACITY_BLOCK` sets the launch template's market type to `capacity-block` and targets the reservation in `CapacityReservationId`, which a rule makes mandatory. `SPOT` and `ON_DEMAND` leave the launch template without market options.
- The bootstrap installs the device plugin from the Neuron Helm chart at a pinned version, as the release `neuron` in `kube-system`, and then waits until exactly `NodeCount` nodes are Ready and advertise the instance type's number of `aws.amazon.com/neuron` devices. A node without its devices fails the stack.
- A second node group stack on the same cluster reuses the release when its chart version matches, and fails when it does not, instead of moving the version under the first node group.

One stack carries one node group of one capacity type, because a managed node group's capacity type cannot be changed, and a Capacity Block (fixed end time) and Spot (interruptions) have different lifetimes. A cluster that uses both carries two node group stacks.

## Network policy and instance metadata

- The VPC CNI add-on enforces Kubernetes `NetworkPolicy`. Nothing is blocked until you create a policy.
- Every node requires IMDSv2 with a hop limit of 1, so a pod cannot reach the instance metadata service and take the node role's credentials. A pod with `hostNetwork: true` still can: do not give that to untrusted workloads.
- A pod that needs AWS credentials gets its own role through [EKS Pod Identity](https://docs.aws.amazon.com/eks/latest/userguide/pod-identities.html) (the cluster has the agent add-on). A pod that needs the Region or the instance type takes them from its own settings (`AWS_REGION`) or the node's labels, not from instance metadata.
- The upstream template has an optional FSx for Lustre CSI driver (`FsxFileSystemId`, not set by `0.deploy-cluster.sh`). If you turn it on, give the driver its Region and permissions explicitly; it has not been tried with a hop limit of 1.
- **A cluster built before this change:** running `0.deploy-cluster.sh` again replaces the system node group `system` with `system-imds1`, which moves CoreDNS and the other system pods. Running `1.add-neuron-nodegroup.sh` again updates each Neuron node group's launch template, which replaces its nodes; on a Capacity Block set `NODE_COUNT=0` first, because the node group refuses the change while it has an instance.
- The hop limit and network policy have not been run on Trainium nodes; the rows under [Verified environment](#verified-environment) predate them.

## Prerequisites

- AWS CLI v2 with credentials that can create VPC, EKS, IAM, Lambda, CodeBuild and CloudFormation resources, and `kubectl`.
- The Availability Zone that offers the Trainium instance type. For a Capacity Block it is the zone of the reservation; `aws ec2 describe-capacity-reservations` shows it.
- Service quota for the instance type: "Running On-Demand Trn instances" or "All Trn Spot Instance Requests", in vCPUs.

## Deploy

Set the Region, the cluster name and the Trainium Availability Zone, then deploy the VPC and the cluster:

```bash
export AWS_REGION=ap-southeast-4
export CLUSTER_NAME=neuron-eks
export NODE_AZ=ap-southeast-4c
./0.deploy-cluster.sh
```

The script names the second subnet's zone itself; set `SECOND_AZ` to choose it. Set `ADMIN_ROLE_ARN` to give another IAM role cluster-admin access.

Add a Spot node group of one trn2.3xlarge:

```bash
CAPACITY_TYPE=SPOT ./1.add-neuron-nodegroup.sh
```

Add a node group of one trn2.48xlarge with all 16 EFA interfaces on a Capacity Block:

```bash
export CAPACITY_RESERVATION_ID=cr-0123456789abcdef0
INSTANCE_TYPE=trn2.48xlarge EFA_INTERFACES=16 CAPACITY_TYPE=CAPACITY_BLOCK ./1.add-neuron-nodegroup.sh
```

Add a node group on a Capacity Block. Create it after the block has started; before that, the instances cannot launch and the stack fails. `NODE_COUNT=0` creates the node group and the device plugin without nodes:

```bash
export CAPACITY_RESERVATION_ID=cr-0123456789abcdef0
CAPACITY_TYPE=CAPACITY_BLOCK ./1.add-neuron-nodegroup.sh
```

The script ends by listing the node group's nodes:

```text
NAME                                             CAPACITY   NEURON   CORES
ip-10-0-27-110.ap-southeast-4.compute.internal   SPOT       1        4
```

`NEURON` is the `aws.amazon.com/neuron` devices and `CORES` the `aws.amazon.com/neuroncore` logical NeuronCores of each node.

## Verify a node

Run `neuron-ls` and one matrix multiplication on a Neuron node:

```bash
kubectl apply -f - <<'EOF'
apiVersion: batch/v1
kind: Job
metadata:
  name: neuron-smoke
spec:
  backoffLimit: 0
  activeDeadlineSeconds: 1800
  template:
    spec:
      restartPolicy: Never
      tolerations:
        - key: aws.amazon.com/neuron
          operator: Exists
          effect: NoSchedule
      containers:
        - name: smoke
          image: public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04
          command: ["bash", "-c"]
          args:
            - neuron-ls && python3 -c 'import torch, torch_neuronx; x = torch.randn(512, 512, device="neuron"); print("matmul on", x.device, float((x @ x).sum().cpu()))'
          resources:
            limits:
              aws.amazon.com/neuron: 1
EOF
kubectl wait --for=condition=complete job/neuron-smoke --timeout=30m
kubectl logs job/neuron-smoke
```

The log shows the device table of `neuron-ls` and a line `matmul on neuron:0` followed by a number.

## Monitoring

[`observability/neuron-observer`](../../observability/neuron-observer/) turns on the Neuron Observer in the same `neuron` release and shows its metrics in an in-cluster Prometheus and Grafana.

## Remove

Delete in the reverse order of creation: monitoring first, then every node group stack, then the cluster, then the VPC.

```bash
aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "$CLUSTER_NAME-neuron-spot"
aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "$CLUSTER_NAME-neuron-spot"
aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "$CLUSTER_NAME"
aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "$CLUSTER_NAME"
aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "$CLUSTER_NAME-vpc"
```

A Capacity Block node group stack is deleted the same way, with its own stack name, for example `$CLUSTER_NAME-neuron-capacity-block`. EC2 reclaims the instances of a Capacity Block before the block ends regardless of the stack.

## Known limits

- trn2.3xlarge and trn2.48xlarge, one node per node group, have been run with this template. Other instance types need their row in the template's `NeuronDevices` mapping, with their device and EFA interface counts.
- `EFA_INTERFACES` is 0 or the instance type's full EFA interface count: 1 on trn2.3xlarge, 16 on trn2.48xlarge (one per network card). The first EFA interface replaces the default network interface and carries the node's IP address, with the cluster security group; on trn2.48xlarge the other 15 cards get an EFA-only interface each, which takes no IP address. The template installs the EFA device plugin chart `aws-efa-k8s-device-plugin` once per cluster, and the bootstrap then also waits for that many `vpc.amazonaws.com/efa`. A managed node group cannot change its launch template and its size in one update: change `EFA_INTERFACES` with `NODE_COUNT=0` first, then set the count.
- `ROOT_VOLUME_SIZE` is the root volume in GiB (default 200). Every pod's `emptyDir` and every pulled image share it. When the kubelet runs low on it, it evicts pods. A trn2.48xlarge that runs one pod per Neuron device, each building its own Python environment, needs about 2000 GiB. Like `EFA_INTERFACES`, it is part of the launch template: on a Capacity Block the node group refuses a launch template change while it has any instance, so set `NODE_COUNT=0`, wait until the instance has terminated, then change `ROOT_VOLUME_SIZE` and set the count again.
- The device plugin is installed without the Neuron scheduler extension (`scheduler.enabled` of the Neuron Helm chart is false). A pod that requests one `aws.amazon.com/neuron` device is admitted on any node. On a trn2.48xlarge, a pod that requests more than one device can be given devices that are not adjacent, and the kubelet then rejects it with `UnexpectedAdmissionError` ("The requested Neuron resources are invalid without the k8s-neuron-scheduler"). Request one device per pod, or install the scheduler extension for multi-device pods.
- On trn2.3xlarge the EFA interface can be attached, but Neuron does not use EFA on that instance type ([Trn2 architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trn2-arch.html): "the trn2.3xlarge does not use NeuronLink interconnect or EFA networking"), and registering Neuron device memory with it fails. Use trn2.48xlarge for anything that moves device memory over EFA, within one node or across nodes.
- There is no autoscaler: a node group has a fixed size, set with `NODE_COUNT`.
- The bootstrap's CodeBuild role is cluster-admin on the cluster through an EKS access entry, and reaches the cluster's public API endpoint.

## Verified environment

| Date | Neuron SDK | Instance | Orchestrator | Capacity | Helm chart | Upstream awsome-distributed-ai | Verified in |
|---|---|---|---|---|---|---|---|
| 2026-12-12 | 2.34.0 (device plugin 2.34.0.0) | trn2.3xlarge, 1 and 2 nodes, and back to 0 | Amazon EKS 1.36 | Spot | neuron-helm-chart 1.12.0 | `0da8f9a` | #2 |
| 2026-12-12 | 2.34.0 (device plugin 2.34.0.0) | trn2.3xlarge, 1 node, the node group stack completed in 2 minutes 17 seconds | Amazon EKS 1.36 | Capacity Block | neuron-helm-chart 1.12.0 | `0da8f9a` | #2 |
