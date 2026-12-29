#!/bin/bash
# Run /vibesys:optimize headless on this Trainium2 machine and collect what it produced in $OUT.
# Model access comes from the environment: ANTHROPIC_BASE_URL and ANTHROPIC_AUTH_TOKEN (or ANTHROPIC_API_KEY).
set -euo pipefail
PREFIX=${PREFIX:-/opt/vibesys-trn2}
TASK=${TASK:-dense-qwen3-0.6b-trn2}
BUDGET=${BUDGET:-75m}
FANOUT=${FANOUT:-3}
# The image says which model its Claude Code runs (Dockerfile); outside it, set MODEL.
MODEL=${MODEL:-${CLAUDE_MODEL:?set MODEL (the image sets CLAUDE_MODEL)}}
OUT=${OUT:-$HOME/out}
WORK=${WORK:-$HOME/work}
# The repository the run works on a copy of: the bundled megakernel examples, or a checkout that
# holds its own .vibesys/tasks.
SOURCE=${SOURCE:-$PREFIX/vibesys/examples/kernels/megakernels}
MODE_FLAGS=${MODE_FLAGS---megakernel-divide-and-conquer}
export PATH="$PREFIX/bin:/opt/aws/neuron/bin:$PATH" VIBESYS_CLI="$PREFIX/bin/vibesys-cli"
export ANTHROPIC_MODEL="$MODEL" ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL" CLAUDE_CODE_SUBAGENT_MODEL="$MODEL"
export DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
# Without this, `claude -p` stops background subagents 10 minutes after the lead's last turn, which
# ends a run whose workers take longer.
export CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0
# Some gateways cache nothing for requests that use Claude Code's mid-conversation system messages
# (every turn is then billed in full). Set to 0 if yours does.
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=${CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS:-1}
mkdir -p "$OUT" "$HOME/.config/vibesys"

neuron-ls | tee "$OUT/neuron-ls.txt"
# The harness passes every input tensor to the four ranks through shared memory; containers get
# 64 MB unless told otherwise, and then every check fails. Refuse before spending model calls.
shm_kb=$(df -Pk /dev/shm | awk 'NR==2 {print $2}')
[ "$shm_kb" -ge $((2 * 1024 * 1024)) ] || { echo "/dev/shm is ${shm_kb} KB; at least 2 GB is needed" >&2; exit 2; }
cat > "$HOME/.config/vibesys/cli.toml" <<TOML
version = "0.2"

[placements.trn]
kind = "local"
[placements.trn.resources.neuron]
count = 4
cores_per_device = 4
TOML

# An earlier attempt on a node that went left its commits in $OUT: take up from them.
if [ ! -d "$WORK/.git" ] && [ -f "$OUT/checkpoint.bundle" ] && git clone -q "$OUT/checkpoint.bundle" "$WORK" 2>/dev/null; then
  git -C "$WORK" fetch -q "$OUT/checkpoint.bundle" '+refs/heads/*:refs/remotes/checkpoint/*'
  for b in $(git -C "$WORK" for-each-ref --format='%(refname:lstrip=3)' refs/remotes/checkpoint); do
    git -C "$WORK" show-ref -q "refs/heads/$b" || git -C "$WORK" branch -q --no-track "$b" "checkpoint/$b"
  done
  echo "resumed from $OUT/checkpoint.bundle" | tee "$OUT/resumed"
fi
if [ ! -d "$WORK/.git" ] && [ -d "$SOURCE/.git" ]; then
  cp -r "$SOURCE" "$WORK"
elif [ ! -d "$WORK/.git" ]; then
  cp -r "$SOURCE" "$WORK"
  git -C "$WORK" init -q -b main
  git -C "$WORK" -c user.name=vibesys -c user.email=vibesys@example.invalid add -A
  git -C "$WORK" -c user.name=vibesys -c user.email=vibesys@example.invalid commit -qm "megakernel example tasks"
fi
git config --global user.name vibesys
git config --global user.email vibesys@example.invalid

claude plugin marketplace add "$PREFIX/vibesys"
claude plugin install vibesys@vibesys
claude plugin install vibesys-kernels-trainium@vibesys

cd "$WORK"
base=$(git rev-parse HEAD)
date -u +%FT%TZ > "$OUT/started"
# A Spot node can go at any minute, and the work tree goes with it: keep the commits in $OUT as they are made.
checkpoint() {
  git -C "$WORK" bundle create -q "$OUT/.checkpoint.tmp" --all 2>/dev/null && mv -f "$OUT/.checkpoint.tmp" "$OUT/checkpoint.bundle"
}
( while sleep "${CHECKPOINT_SECONDS:-300}"; do checkpoint || true; done ) &
checkpointer=$!
set +e
timeout "${HARD_LIMIT:-150m}" claude -p "/vibesys:optimize $TASK $MODE_FLAGS --budget time $BUDGET --fanout $FANOUT" \
  --dangerously-skip-permissions --max-budget-usd "${MAX_USD:-200}" --verbose --output-format stream-json < /dev/null > "$OUT/claude.jsonl" 2> "$OUT/claude.stderr"
echo $? > "$OUT/claude.exit"
set -e
kill "$checkpointer" 2>/dev/null || true
date -u +%FT%TZ > "$OUT/finished"
rm -f "$OUT/done" "$OUT/failed"
git -C "$WORK" bundle create "$OUT/result.bundle" --all
git -C "$WORK" log --all --format='%h %ci %d %s' > "$OUT/result-log.txt"
"$VIBESYS_CLI" --help > "$OUT/cli-help.txt" 2>&1 || true
# A headless agent exits 0 even when it did nothing, and the result branch exists before anything was
# gained: it starts at the base commit. Only a branch that moved is a result.
rm -f "$OUT/no-gain"
"$VIBESYS_CLI" result --json --task "$TASK" > "$OUT/result.json" 2> "$OUT/result.stderr" || true
if ! head=$(git -C "$WORK" rev-parse -q --verify "refs/heads/vibesys/result/$TASK"); then
  echo "no result branch vibesys/result/$TASK" >&2
  touch "$OUT/failed"
  exit 1
elif [ "$head" = "$base" ]; then
  echo "no gain: vibesys/result/$TASK is still the base commit $base; the agent's report is in claude.jsonl" >&2
  touch "$OUT/no-gain"
  exit 3
fi
touch "$OUT/done"
