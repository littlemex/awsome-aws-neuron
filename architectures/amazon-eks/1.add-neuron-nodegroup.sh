#!/usr/bin/env bash
# Adds one Trainium node group (one capacity type) to the cluster made by 0.deploy-cluster.sh.
#
#   export AWS_REGION=ap-southeast-4 CLUSTER_NAME=neuron-eks
#   CAPACITY_TYPE=SPOT ./1.add-neuron-nodegroup.sh
#   CAPACITY_TYPE=CAPACITY_BLOCK CAPACITY_RESERVATION_ID=cr-0123456789abcdef0 ./1.add-neuron-nodegroup.sh
#   EFA_INTERFACES=1 CAPACITY_TYPE=SPOT ./1.add-neuron-nodegroup.sh   # attach EFA and install its device plugin
#   INSTANCE_TYPE=trn2.48xlarge EFA_INTERFACES=16 CAPACITY_TYPE=CAPACITY_BLOCK CAPACITY_RESERVATION_ID=cr-... ./1.add-neuron-nodegroup.sh
set -euo pipefail
: "${AWS_REGION:?set AWS_REGION}" "${CLUSTER_NAME:?set CLUSTER_NAME}" "${CAPACITY_TYPE:?set CAPACITY_TYPE (CAPACITY_BLOCK, SPOT or ON_DEMAND)}"
SUFFIX=$(echo "$CAPACITY_TYPE" | tr 'A-Z_' 'a-z-')
NODE_GROUP=${NODE_GROUP:-neuron-$SUFFIX}
out() { aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "$1" --query "Stacks[0].Outputs[?OutputKey=='$2'].OutputValue" --output text; }
aws cloudformation deploy --region "$AWS_REGION" --stack-name "$CLUSTER_NAME-$NODE_GROUP" \
  --template-file "$(dirname "$0")/assets/eks-add-neuron-nodegroup.yaml" --capabilities CAPABILITY_IAM \
  --parameter-overrides ClusterName="$CLUSTER_NAME" NodeGroupName="$NODE_GROUP" \
    PrivateSubnetId="$(out "$CLUSTER_NAME-vpc" PrivateSubnetId)" NodeRoleArn="$(out "$CLUSTER_NAME" NodeRoleArn)" \
    CapacityType="$CAPACITY_TYPE" CapacityReservationId="${CAPACITY_RESERVATION_ID:-}" \
    NodeCount="${NODE_COUNT:-1}" InstanceType="${INSTANCE_TYPE:-trn2.3xlarge}" \
    EfaInterfaces="${EFA_INTERFACES:-0}" RootVolumeSize="${ROOT_VOLUME_SIZE:-200}" ClusterSecurityGroupId="$(out "$CLUSTER_NAME" ClusterSecurityGroupId)"
kubectl get nodes -l "eks.amazonaws.com/nodegroup=$NODE_GROUP" \
  -o custom-columns='NAME:.metadata.name,CAPACITY:.metadata.labels.eks\.amazonaws\.com/capacityType,NEURON:.status.allocatable.aws\.amazon\.com/neuron,CORES:.status.allocatable.aws\.amazon\.com/neuroncore,EFA:.status.allocatable.vpc\.amazonaws\.com/efa'
