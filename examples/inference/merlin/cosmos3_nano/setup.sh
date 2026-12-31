#!/usr/bin/env bash
# Installs merlin at MERLIN_COMMIT and its Python dependencies under PREFIX, next to the image's Neuron SDK.
# Runs in the Job's pod, or at image build time (Dockerfile). Does nothing when PREFIX already holds MERLIN_COMMIT.
set -euo pipefail
: "${PREFIX:?}" "${MERLIN_COMMIT:?}"
S=$(cd "$(dirname "$0")" && pwd)
[ "$(cat "$PREFIX/merlin.commit" 2> /dev/null)" = "$MERLIN_COMMIT" ] && exit 0
mkdir -p "$PREFIX"
# A venv that sees the image's packages; the constraints keep pip from replacing the Neuron SDK's own.
python3 -m venv --system-site-packages "$PREFIX/venv"
python3 -c "
from importlib.metadata import version
for n in ('torch', 'libtorch-neuronx-lite', 'nki', 'numpy'):
    print(f'{n}=={version(n)}')" > "$PREFIX/constraints.txt"
"$PREFIX/venv/bin/pip" install -q --no-cache-dir -c "$PREFIX/constraints.txt" -r "$S/requirements-eks.txt"
# merlin is a SHA-256 repository: the 64-character commit is not a typo. This fetches littlemex/merlin, a fork of
# https://github.com/uw-syfi/merlin that carries verified but not yet upstreamed Trainium2 performance work for
# cosmos3_nano -- see the README's "Opt-in performance flags on this fork" for what MERLIN_COMMIT below pins.
rm -rf "$PREFIX/merlin"
git init -q --object-format=sha256 "$PREFIX/merlin"
git -C "$PREFIX/merlin" fetch -q --depth 1 https://github.com/littlemex/merlin.git "$MERLIN_COMMIT"
git -C "$PREFIX/merlin" checkout -q --detach FETCH_HEAD
git -C "$PREFIX/merlin" rev-parse HEAD > "$PREFIX/merlin.commit"
