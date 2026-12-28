#!/usr/bin/env python3
"""Hardens the fetched upstream eks-cluster.yaml in place, before it is deployed:

  * the VPC CNI add-on enforces Kubernetes NetworkPolicy;
  * the system node group gets a launch template: IMDSv2 required, hop limit 1.

Each edit is anchored on text that must occur exactly once, so a changed upstream template fails here
instead of being deployed without the change.
"""
import sys

VPC_CNI = """      AddonName: vpc-cni
"""
NETWORK_POLICY = """      ConfigurationValues: '{"enableNetworkPolicy": "true"}'
"""

NODE_GROUP = """  SystemNodeGroup:
    Type: AWS::EKS::Nodegroup
"""
LAUNCH_TEMPLATE = """  # A pod is one network hop further from the instance metadata service than the node, so with a hop
  # limit of 1 it cannot fetch the node role's credentials. Pods with hostNetwork still can.
  SystemLaunchTemplate:
    Type: AWS::EC2::LaunchTemplate
    Properties:
      LaunchTemplateData:
        MetadataOptions:
          HttpTokens: required
          HttpPutResponseHopLimit: 1

"""

# A node group created without a launch template cannot be given one. The new name makes CloudFormation
# create this group and then delete the old "system" group.
NAME = """      NodegroupName: system
"""
NAME_WITH_TEMPLATE = """      NodegroupName: system-imds1
      LaunchTemplate:
        Id: !Ref SystemLaunchTemplate
        Version: !GetAtt SystemLaunchTemplate.LatestVersionNumber
"""


def harden(text):
    for anchor, replacement in ((VPC_CNI, VPC_CNI + NETWORK_POLICY),
                                (NODE_GROUP, LAUNCH_TEMPLATE + NODE_GROUP),
                                (NAME, NAME_WITH_TEMPLATE)):
        found = text.count(anchor)
        if found != 1:
            raise SystemExit(f"[ERROR] expected {anchor.strip()!r} once in the cluster template, found {found}")
        text = text.replace(anchor, replacement)
    return text


if __name__ == "__main__":
    path = sys.argv[1]
    with open(path) as f:
        hardened = harden(f.read())
    with open(path, "w") as f:
        f.write(hardened)
