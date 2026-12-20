#!/usr/bin/env bash
# Builds every case of bench.py to a NEFF in the pinned image, profiles each NEFF in three separate runs on the trn2
# host with neuron-explorer, and writes nki-roofline-result.json. Run it on the trn2 instance itself (no Kubernetes).
#   ./run.sh      RESULT_DIR (default ~/awsome-aws-neuron-results), WORK_DIR (absolute, default /tmp/nki-roofline-$USER),
#                 BUILD_JOBS (default 8) and ALLOW_DIRTY=1 are optional
set -euo pipefail
cd "$(dirname "$0")"
BENCH=$(pwd)
IMAGE=public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b
NEURON_BIN=/opt/aws/neuron/bin
RESULT_DIR=${RESULT_DIR:-$HOME/awsome-aws-neuron-results}
WORK_DIR=${WORK_DIR:-/tmp/nki-roofline-$(id -un)}
BUILD_JOBS=${BUILD_JOBS:-8}
RESULT=$RESULT_DIR/nki-roofline-result.json
export NEURON_LOGICAL_NC_CONFIG=2 NKR_IMAGE=$IMAGE

for c in docker git python3 curl "$NEURON_BIN/neuron-explorer" "$NEURON_BIN/neuron-ls"; do
  command -v "$c" > /dev/null || { echo "[ERROR] $c not found; see Prerequisites in README.md" >&2; exit 1; }
done
# WORK_DIR is deleted at the start, so it must be a directory this script made (or a new one).
case "$WORK_DIR" in /?*) ;; *) echo "[ERROR] WORK_DIR must be an absolute path" >&2; exit 1 ;; esac
if [ -e "$WORK_DIR" ] && [ ! -f "$WORK_DIR/.nki-roofline" ]; then
  echo "[ERROR] $WORK_DIR exists and was not made by this script; choose another WORK_DIR" >&2; exit 1
fi
mkdir -p "$RESULT_DIR"
rm -f "$RESULT"
tree_clean=true
if [ -n "$(git status --porcelain -- .)" ]; then
  [ "${ALLOW_DIRTY:-}" = 1 ] || { echo "[ERROR] uncommitted changes in $BENCH; commit them or set ALLOW_DIRTY=1" >&2; exit 1; }
  tree_clean=false
fi

# Facts about the host, gathered before the measurement; passed to Python as JSON, never spliced into code.
token=$(curl -sf -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' || true)
md() { curl -sf -m 2 -H "X-aws-ec2-metadata-token: $token" "http://169.254.169.254/latest/meta-data/$1" || true; }
export NKR_INSTANCE_TYPE=$(md instance-type) NKR_LIFE_CYCLE=$(md instance-life-cycle)
export NKR_LS=$("$NEURON_BIN/neuron-ls" --json-output)
export NKR_HOST_PKGS=$(dpkg-query -W -f '${Package} ${Version}\n' aws-neuronx-tools aws-neuronx-runtime-lib aws-neuronx-dkms 2> /dev/null || true)
read -r chips cores_per_chip < <(python3 -c 'import json, os; d = json.loads(os.environ["NKR_LS"]); print(len(d), d[0]["nc_count"])')
export NKR_COMMIT=$(git rev-parse HEAD) NKR_TREE_CLEAN=$tree_clean NKR_STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)

rm -rf "$WORK_DIR" && mkdir -p "$WORK_DIR" && touch "$WORK_DIR/.nki-roofline"
docker pull -q "$IMAGE" > /dev/null
export NKR_IMAGE_PKGS=$(docker run --rm --entrypoint python3 "$IMAGE" -c \
  'import importlib.metadata as m, json; print(json.dumps({p: m.version(p) for p in ("nki", "neuronx-cc")}))')

cases=$(python3 bench.py cases)
echo "[INFO] building $(echo "$cases" | wc -l) NEFFs, $BUILD_JOBS at a time"
mkdir -p "$WORK_DIR/build"
echo "$cases" | xargs -P "$BUILD_JOBS" -I{} sh -c 'docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$1:/bench:ro" -v "$2:/work" \
  --entrypoint python3 "$3" /bench/bench.py build /work "$4" > "$2/$4.build.log" 2>&1' _ "$BENCH" "$WORK_DIR/build" "$IMAGE" {} || true
builds_ok=true
for n in $cases; do
  grep -qx "\[OK\] $n" "$WORK_DIR/build/$n.build.log" 2> /dev/null && [ -f "$WORK_DIR/build/$n/kernel.neff" ] \
    || { echo "[ERROR] build of $n failed; see $WORK_DIR/build/$n.build.log" >&2; builds_ok=false; }
done
export NKR_BUILDS_OK=$builds_ok

# Three runs one after the other. In a run every case is captured once, one capture per chip at a time, on the first
# logical core of its chip, so a capture never shares a chip with another one.
echo "[INFO] profiling every NEFF in 3 runs on $chips chips"
for k in 1 2 3; do
  i=0
  for n in $cases; do
    [ -f "$WORK_DIR/build/$n/kernel.neff" ] || continue
    d=$WORK_DIR/run$k/$n
    mkdir -p "$d"
    core=$(( (i % chips) * cores_per_chip )); i=$((i + 1))
    ( cd "$d" \
      && NEURON_RT_VISIBLE_CORES=$core timeout 600 "$NEURON_BIN/neuron-explorer" capture -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff > capture.log 2>&1 \
      && timeout 600 "$NEURON_BIN/neuron-explorer" view -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff --output-format summary-json 2> view-summary.log > s.json \
      && timeout 900 "$NEURON_BIN/neuron-explorer" view -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff --output-format json --output-file t.json > view-trace.log 2>&1 \
      && python3 "$BENCH/bench.py" extract . && rm -f t.json p.ntff ) || echo "[ERROR] run $k of $n failed; see $d" >&2 &
    [ $((i % chips)) -eq 0 ] && wait
  done
  wait
done

export NKR_FINISHED=$(date -u +%Y-%m-%dT%H:%M:%SZ)
python3 - "$WORK_DIR/meta.json" <<'EOF'
import json, os, sys
e = os.environ
ls = json.loads(e["NKR_LS"])
host = dict(l.split(None, 1) for l in e["NKR_HOST_PKGS"].splitlines() if l.strip())
json.dump({"example": "micro-benchmarks/nki-roofline", "commit": e["NKR_COMMIT"], "tree_clean": e["NKR_TREE_CLEAN"] == "true",
           "started": e["NKR_STARTED"], "finished": e["NKR_FINISHED"],
           "node": {"instance_type": e["NKR_INSTANCE_TYPE"], "capacity_type": e["NKR_LIFE_CYCLE"], "neuron_chips": len(ls),
                    "logical_neuroncore_config": ls[0].get("logical_neuroncore_config")},
           "images": {"build": e["NKR_IMAGE"]}, "packages": {**json.loads(e["NKR_IMAGE_PKGS"]), **host},
           "builds_ok": e["NKR_BUILDS_OK"] == "true"}, open(sys.argv[1], "w"))
EOF
python3 bench.py report "$WORK_DIR" "$WORK_DIR/meta.json" "$RESULT" && rc=0 || rc=$?
echo "[INFO] result: $RESULT (per-engine busy intervals of every capture: $WORK_DIR/run<k>/<case>/compact.json)"
exit $rc
