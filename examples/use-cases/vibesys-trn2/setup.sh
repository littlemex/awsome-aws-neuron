#!/bin/bash
# Install the pinned Claude Code, vibesys-cli and vibesys source under $PREFIX. Needs curl, git, tar.
set -euo pipefail
PREFIX=${PREFIX:-$HOME/vibesys-trn2}
# Newer models refuse older clients: Claude Opus 5.6 needs 2.1.323 or newer.
CLAUDE_VERSION=2.1.348
CLAUDE_SHA512=Iv4CYqkqq2qW5HaucNXZxc+iww//KiZqpgjoKRm/uT4NcXxSGJAdCUE5t2MCar7K9L5N+UuRb3G+L3Awvea9qQ==
CLI_VERSION=0.3.1-neuron.4be2b9c.idle1
GO_VERSION=1.25.0
GO_SHA256=2852af0cb20a13139b3448992e69b868e50ed0f8a1e5940ee1de9e19a123b613
VIBESYS_COMMIT=4be2b9c9011ec1096f40728358ba5cd576ed8098

here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$PREFIX/bin"
# Unpacked with Python: the tar of newer distributions uses a system call that older container
# builders refuse ("Cannot open: Function not implemented").
untar() { python3 -c 'import sys, tarfile; tarfile.open(sys.argv[1]).extractall(filter="tar")' "$1"; }
work=$(mktemp -d)
cd "$work"
curl -fsSL -o claude.tgz "https://registry.npmjs.org/@anthropic-ai/claude-code-linux-x64/-/claude-code-linux-x64-$CLAUDE_VERSION.tgz"
python3 - <<PY
import base64, hashlib, sys
got = base64.b64encode(hashlib.sha512(open("claude.tgz", "rb").read()).digest()).decode()
sys.exit(0 if got == "$CLAUDE_SHA512" else "claude tarball checksum mismatch")
PY
untar claude.tgz
install -m 0755 package/claude "$PREFIX/bin/claude"

if [ ! -d "$PREFIX/vibesys" ]; then
  git init -q "$PREFIX/vibesys"
  git -C "$PREFIX/vibesys" fetch -q --depth 1 https://github.com/uw-syfi/vibesys "$VIBESYS_COMMIT"
  git -C "$PREFIX/vibesys" checkout -q FETCH_HEAD
fi
# The released vibesys-cli 0.3.0 has no Neuron placements (the change is newer than the release), so
# build the CLI from the pinned source. Replace with a released CLI once one has them:
# https://github.com/uw-syfi/vibesys/issues/4381
curl -fsSL -o go.tgz "https://go.dev/dl/go$GO_VERSION.linux-amd64.tar.gz"
echo "$GO_SHA256  go.tgz" | sha256sum -c
untar go.tgz
# patches/0001: the driver reports a page on every idle core, which the CLI takes for another process
# (https://github.com/littlemex/awsome-aws-neuron/issues/58). Applied to the CLI only.
git -C "$PREFIX/vibesys" apply "$here"/patches/*.patch
(cd "$PREFIX/vibesys/cli" && CGO_ENABLED=0 GOTOOLCHAIN=local GOPATH="$work/gopath" GOCACHE="$work/gocache" \
  "$work/go/bin/go" build -modcacherw -trimpath -buildvcs=false -ldflags "-s -w -X main.version=$CLI_VERSION" \
  -o "$PREFIX/bin/vibesys-cli" ./cmd/vibesys-cli)

"$PREFIX/bin/claude" --version
"$PREFIX/bin/vibesys-cli" --version
