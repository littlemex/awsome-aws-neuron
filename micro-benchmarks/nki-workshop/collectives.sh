#!/usr/bin/env bash
# Sweeps nccom-test, the collective benchmark of the Neuron tools package, over collectives, rank counts and message
# sizes on one trn2 instance, and writes one JSON report per (collective, ranks) to RESULT_DIR.
#   ./collectives.sh   RESULT_DIR (default ~/awsome-aws-neuron-results/nki-workshop/collectives),
#                      OPS (default "all_reduce all_gather reduce_scatter all_to_all"), RANKS (default "4 8 16 32 64"),
#                      MIN_BYTES (default 8), MAX_BYTES (default 512M), DTYPE (default bf16)
set -euo pipefail
NEURON_BIN=/opt/aws/neuron/bin
RESULT_DIR=${RESULT_DIR:-$HOME/awsome-aws-neuron-results/nki-workshop/collectives}
OPS=${OPS:-all_reduce all_gather reduce_scatter all_to_all}
RANKS=${RANKS:-4 8 16 32 64}
# nccom-test runs neuron-bench, which it looks up on PATH
export PATH=$NEURON_BIN:$PATH
command -v "$NEURON_BIN/nccom-test" > /dev/null || { echo "[ERROR] $NEURON_BIN/nccom-test not found" >&2; exit 1; }
mkdir -p "$RESULT_DIR"
for op in $OPS; do
  for r in $RANKS; do
    echo "[INFO] $op on $r ranks"
    # Sizes go up by 4x from MIN_BYTES; a size that the rank count does not divide is reported as a failure by
    # nccom-test and skipped by summarize.py. -n 20 timed iterations after -w 5 warm-up iterations per size.
    "$NEURON_BIN/nccom-test" "$op" -r "$r" -d "${DTYPE:-bf16}" -b "${MIN_BYTES:-8}" -e "${MAX_BYTES:-512M}" -f 4 \
      -n 20 -w 5 --non-interactive --report-to-json-file "$RESULT_DIR/${op}_r$r.json" > "$RESULT_DIR/${op}_r$r.log" 2>&1 \
      || echo "[WARN] $op on $r ranks reported failures; see $RESULT_DIR/${op}_r$r.log"
  done
done
