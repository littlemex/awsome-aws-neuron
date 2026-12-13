#!/usr/bin/env bash
# Runs the SkyRL GRPO smoke test on the current kubectl context and prints the result.
# Usage: ./run.sh [--delete]   (--delete removes the Job and the ConfigMap afterwards)
set -euo pipefail
cd "$(dirname "$0")"
kubectl delete job grpo-skyrl --ignore-not-found --wait=true
kubectl create configmap grpo-skyrl-scripts --dry-run=client -o yaml \
  --from-file=setup.sh --from-file=rollout.sh --from-file=trainer.sh --from-file=prepare_gsm8k.py \
  --from-file=patches/skyrl-neuron.patch | kubectl apply -f -
kubectl apply -f kubernetes/grpo-skyrl-job.yaml
echo "[RUN] waiting for job/grpo-skyrl (compilation takes most of the run)"
for _ in $(seq 1 540); do
  state=$(kubectl get job grpo-skyrl -o jsonpath='{.status.succeeded}{.status.failed}')
  [ -n "$state" ] && break
  sleep 10
done
log=grpo-skyrl-$(date +%Y%m%d-%H%M%S).log
kubectl logs job/grpo-skyrl -c trainer > "$log"
grep -aoE "\[TRAINER\].*|'(trainer/global_step|reward/avg_raw_reward|timing/generate|timing/train_critic_and_policy|timing/sync_weights|timing/step)': [^,}]*" "$log" || true
echo "[RUN] full trainer log: $PWD/$log"
ok=$(kubectl get job grpo-skyrl -o jsonpath='{.status.succeeded}')
if [ "${1:-}" = "--delete" ]; then
  kubectl delete job grpo-skyrl
  kubectl delete configmap grpo-skyrl-scripts
fi
[ "$ok" = 1 ] && echo "[OK] SkyRL GRPO finished" || { echo "[ERROR] job/grpo-skyrl did not succeed"; exit 1; }
