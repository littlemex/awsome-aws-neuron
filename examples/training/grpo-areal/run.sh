#!/usr/bin/env bash
# Runs the AReaL GRPO smoke test on the current kubectl context and prints the result.
# Usage: ./run.sh [--delete]   (--delete removes the Job and the ConfigMap afterwards)
set -euo pipefail
cd "$(dirname "$0")"
kubectl delete job grpo-areal --ignore-not-found --wait=true
kubectl create configmap grpo-areal-scripts --dry-run=client -o yaml \
  --from-file=setup.sh --from-file=rollout.sh --from-file=trainer.sh --from-file=gsm8k_rlvr.py \
  --from-file=patches/areal-neuron.patch | kubectl apply -f -
kubectl apply -f kubernetes/grpo-areal-job.yaml
echo "[RUN] waiting for job/grpo-areal (compilation takes most of the 20 minutes)"
for _ in $(seq 1 540); do
  state=$(kubectl get job grpo-areal -o jsonpath='{.status.succeeded}{.status.failed}')
  [ -n "$state" ] && break
  sleep 10
done
log=grpo-areal-$(date +%Y%m%d-%H%M%S).log
kubectl logs job/grpo-areal -c trainer > "$log"
grep -aoE '\[TRAINER\].*|Train step [0-9]+/[0-9]+ done.*|ppo_actor/task_reward/avg *│ *[-0-9.e+]+|timeperf/update_weights *│ *[-0-9.e+]+' "$log" || true
echo "[RUN] full trainer log: $PWD/$log"
ok=$(kubectl get job grpo-areal -o jsonpath='{.status.succeeded}')
if [ "${1:-}" = "--delete" ]; then
  kubectl delete job grpo-areal
  kubectl delete configmap grpo-areal-scripts
fi
[ "$ok" = 1 ] && echo "[OK] AReaL GRPO finished" || { echo "[ERROR] job/grpo-areal did not succeed"; exit 1; }
