#!/bin/bash
# Build the image and push it to ECR; prints the reference by digest.
#   ./build.sh <registry>/<repository>      (needs docker buildx and an ECR login)
set -euo pipefail
repo=${1:?usage: build.sh <registry>/<repository>}
cd "$(dirname "$0")"
meta=$(mktemp)
docker buildx build --platform linux/amd64 -t "$repo:latest" --push --metadata-file "$meta" .
echo "$repo@$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["containerimage.digest"])' "$meta")"
