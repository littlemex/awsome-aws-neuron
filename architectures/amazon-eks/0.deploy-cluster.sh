#!/usr/bin/env bash
# Deploys the VPC and the EKS cluster from awslabs/awsome-distributed-ai's amazon-eks templates, fetched at a
# pinned commit and checked against pinned SHA-256 digests, as two stacks. Nothing in them is Neuron specific;
# the Neuron node groups are added afterwards by 1.add-neuron-nodegroup.sh. After the check,
# assets/harden-eks-cluster.py turns on NetworkPolicy and limits the system nodes' instance metadata to one hop.
#
#   export AWS_REGION=ap-southeast-4 CLUSTER_NAME=neuron-eks NODE_AZ=ap-southeast-4c
#   ./0.deploy-cluster.sh
set -euo pipefail
: "${AWS_REGION:?set AWS_REGION}" "${CLUSTER_NAME:?set CLUSTER_NAME}" "${NODE_AZ:?set NODE_AZ (the Availability Zone of the Trainium capacity)}"
UPSTREAM_COMMIT=0da8f9a13de7db18e8ac94637067097a58f0d8df
# file and SHA-256 pairs, checked with sha256sum or shasum so the script also runs on macOS
PINNED="eks-cluster-prerequisites.yaml:bc3d1599dde2e26ec7a4adf8b0f5c256f70a877be4f7d61ce1c2e9f3e9fdb381
eks-cluster.yaml:478c149142de5c9f389321b5702fa8b7854a83123c6b0bca58317e9d085de0e8"
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
for pair in $PINNED; do
  f=${pair%%:*}; want=${pair#*:}
  curl -fsSL "https://raw.githubusercontent.com/awslabs/awsome-distributed-ai/$UPSTREAM_COMMIT/architectures/amazon-eks/assets/$f" -o "$WORK/$f"
  [ "$(sha256 "$WORK/$f")" = "$want" ] || { echo "[ERROR] $f does not match the pinned digest" >&2; exit 1; }
done
python3 "$(dirname "$0")/assets/harden-eks-cluster.py" "$WORK/eks-cluster.yaml"

SECOND_AZ=${SECOND_AZ:-$(aws ec2 describe-availability-zones --region "$AWS_REGION" --query "AvailabilityZones[?ZoneName!='$NODE_AZ'] | [0].ZoneName" --output text)}
aws cloudformation deploy --region "$AWS_REGION" --stack-name "$CLUSTER_NAME-vpc" \
  --template-file "$WORK/eks-cluster-prerequisites.yaml" \
  --parameter-overrides PrimarySubnetAZ="$NODE_AZ" SecondarySubnetAZ="$SECOND_AZ"
out() { aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "$1" --query "Stacks[0].Outputs[?OutputKey=='$2'].OutputValue" --output text; }
aws cloudformation deploy --region "$AWS_REGION" --stack-name "$CLUSTER_NAME" \
  --template-file "$WORK/eks-cluster.yaml" --capabilities CAPABILITY_IAM CAPABILITY_NAMED_IAM \
  --parameter-overrides ClusterName="$CLUSTER_NAME" \
    PrivateSubnetId="$(out "$CLUSTER_NAME-vpc" PrivateSubnetId)" \
    ControlPlaneSubnetId="$(out "$CLUSTER_NAME-vpc" ControlPlaneSubnetId)" \
    NodeSecurityGroupId="$(out "$CLUSTER_NAME-vpc" NodeSecurityGroupId)" \
    ${ADMIN_ROLE_ARN:+AdminRoleArn=$ADMIN_ROLE_ARN}
aws eks update-kubeconfig --region "$AWS_REGION" --name "$CLUSTER_NAME"
