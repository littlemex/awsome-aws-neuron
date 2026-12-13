#!/usr/bin/env bash
# Runs the verl GRPO smoke test on the current kubectl context and prints the result.
# Usage: ./run.sh [--delete]   (--delete removes the Jobs, the Service and the ConfigMap afterwards)
set -euo pipefail
cd "$(dirname "$0")"
kubectl delete job grpo-verl-trainer grpo-verl-rollout --ignore-not-found --wait=true
kubectl create configmap grpo-verl-scripts --dry-run=client -o yaml \
  --from-file=setup.sh --from-file=rollout.sh --from-file=trainer.sh --from-file=launch.py \
  --from-file=patches/verl-neuron.patch | kubectl apply -f -
# The rollout pod is the Ray head, so it starts first.
kubectl apply -f kubernetes/grpo-verl.yaml -l app.kubernetes.io/component=rollout
kubectl wait --for=condition=ready pod -l job-name=grpo-verl-rollout --timeout=15m
kubectl apply -f kubernetes/grpo-verl.yaml
echo "[RUN] waiting for job/grpo-verl-trainer (compilation takes most of the run)"
for _ in $(seq 1 540); do
  state=$(kubectl get job grpo-verl-trainer -o jsonpath='{.status.succeeded}{.status.failed}')
  [ -n "$state" ] && break
  sleep 10
done
log=grpo-verl-$(date +%Y%m%d-%H%M%S).log
kubectl logs job/grpo-verl-trainer > "$log"
grep -aoE '\[TRAINER\].*|step:[0-9]+ |(critic/score/mean|timing_s/gen|timing_s/update_actor|timing_s/update_weights|timing_s/step):[-0-9.e+]+' "$log" || true
echo "[RUN] full trainer log: $PWD/$log"
ok=$(kubectl get job grpo-verl-trainer -o jsonpath='{.status.succeeded}')
if [ "${1:-}" = "--delete" ]; then
  kubectl delete -f kubernetes/grpo-verl.yaml --ignore-not-found
  kubectl delete configmap grpo-verl-scripts
fi
[ "$ok" = 1 ] && echo "[OK] verl GRPO finished" || { echo "[ERROR] job/grpo-verl-trainer did not succeed"; exit 1; }
