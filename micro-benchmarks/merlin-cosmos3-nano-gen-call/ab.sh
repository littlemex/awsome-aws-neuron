#!/usr/bin/env bash
# Runs inside the Job's pod: checks out merlin at MERLIN_BASE and MERLIN_HEAD, captures the transformer calls with
# diffusers on the CPU, computes their FP32 reference, times both commits with bench.py in ROUNDS alternating rounds,
# and prints the result with result_line.py.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
: "${MERLIN_BASE:?}" "${MERLIN_HEAD:?}" "${MERLIN_REPO:?}" "${MODEL_REVISION:?}"
W=/work
cd "$W"
git clone -q "$MERLIN_REPO" merlin
git -C merlin fetch -q "${MERLIN_HEAD_REPO:-$MERLIN_REPO}" "$MERLIN_HEAD"
head_sha=$(git -C merlin rev-parse FETCH_HEAD)
base_sha=$(git -C merlin rev-parse "$MERLIN_BASE")
git -C merlin worktree add -q --detach "$W/base" "$base_sha"
git -C merlin worktree add -q --detach "$W/head" "$head_sha"
python3 -m venv --system-site-packages venv
python3 -c "
from importlib.metadata import version
for n in ('torch', 'libtorch-neuronx-lite', 'nki', 'numpy'):
    print(f'{n}=={version(n)}')" > constraints.txt
venv/bin/pip install -q --no-cache-dir -c constraints.txt -r "$S/requirements.txt"
export PATH="$W/venv/bin:$PATH" NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182
python -c "
import os
from huggingface_hub import snapshot_download
snapshot_download('nvidia/Cosmos3-Nano', revision=os.environ['MODEL_REVISION'], local_dir='/work/model')"
mkdir -p fx res
for name in ${CALLS//,/ }; do
  case $name in
    t2i256) size="--height 256 --width 256 --frames 1" ;;
    t2i480) size="--height 480 --width 832 --frames 1" ;;
    t2v480_93) size="--height 480 --width 832 --frames 93" ;;
    *) echo "[ERROR] unknown call $name" >&2; exit 1 ;;
  esac
  PYTHONPATH=$W/base python -m merlin.serving.cosmos3_nano.bench.capture --model "$W/model" --out "fx/$name.pt" $size
done
PYTHONPATH=$W/base python "$S/gold.py" model fx "$CALLS"
for r in $(seq 1 "$ROUNDS"); do
  sides="base head"
  [ $((r % 2)) = 1 ] || sides="head base"
  for side in $sides; do
    flags=$BASE_FLAGS
    [ "$side" = base ] || flags=$HEAD_FLAGS
    mkdir -p "res/r$r-$side"
    echo "[ab] round $r $side ${flags:-(no flags)}"
    env ${flags//,/ } PYTHONPATH="$W/$side" NEURON_LIBTORCH_CACHE_ROOT="$W/cache-$side" python "$S/bench.py" \
      --model "$W/model" --fixtures "$W/fx" --names "$CALLS" --reps "$REPS" --out "$W/res/r$r-$side/times.json" --outs "$W/res/r$r-$side"
  done
done
if [ "$DECODE" = 1 ]; then # only the head: a merlin without neuron/vae.py decodes on the CPU, which decode_ref.py times
  mkdir -p dec
  python "$S/decode_ref.py" "$W/model" "$W/head/$DECODE_IMAGE" "$W/dec/ref.pt"
  for r in $(seq 1 "$DECODE_ROUNDS"); do
    echo "[ab] decode round $r"
    env ${HEAD_FLAGS//,/ } PYTHONPATH="$W/head" NEURON_LIBTORCH_CACHE_ROOT="$W/cache-head" \
      python "$S/decode_bench.py" "$W/model" "$W/dec/ref.pt" "$W/dec/r$r" 3
  done
fi
python "$S/result.py" --work "$W" --rounds "$ROUNDS" --base "$base_sha" --head "$head_sha" --out "$W/result.json"
python "$S/result_line.py" "$W/result.json" "$S"
