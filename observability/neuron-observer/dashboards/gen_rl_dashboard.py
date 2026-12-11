"""Writes rl-grpo.json: one Grafana dashboard with the RL step metrics (rl_* gauges pushed to the Pushgateway)
on top and the Neuron Observer's device metrics below, for the Prometheus data source with uid "prometheus".

  python3 gen_rl_dashboard.py
"""
import json

DS = {"type": "prometheus", "uid": "prometheus"}


def panel(pid, title, expr, unit, x, y, w=8, h=8, legend="{{run}}"):
    return {"id": pid, "type": "timeseries", "title": title, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "fieldConfig": {"defaults": {"unit": unit, "custom": {"drawStyle": "line", "showPoints": "always", "pointSize": 6}},
                            "overrides": []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom"}},
            "targets": [{"refId": "A", "datasource": DS, "expr": expr, "legendFormat": legend}]}


rl = [("Reward (mean of the step's group)", "rl_reward_mean", "none"),
      ("Policy loss", "rl_loss", "none"),
      ("Gradient norm (before clipping)", "rl_grad_norm", "none"),
      ("Rollout generation time per step", "rl_generate_seconds", "s"),
      ("Training time per step", "rl_train_seconds", "s"),
      ("Rollout throughput", "rl_tokens_per_second", "none")]
panels = [{"id": 100, "type": "row", "title": "RL steps", "gridPos": {"x": 0, "y": 0, "w": 24, "h": 1}}]
for i, (title, metric, unit) in enumerate(rl):
    panels.append(panel(i + 1, title, f'max by (run) ({metric}{{job="rl", run=~"$run"}})', unit,
                        (i % 3) * 8, 1 + (i // 3) * 8))
panels.append({"id": 101, "type": "row", "title": "Trainium (Neuron Observer)", "gridPos": {"x": 0, "y": 17, "w": 24, "h": 1}})
panels.append(panel(11, "NeuronCore utilization (max over cores)", "max by (instance_id) (neuron_core_utilization_max)",
                    "percent", 0, 18, 12, legend="{{instance_id}}"))
panels.append(panel(12, "Device memory used", "sum by (instance_id) ({__name__=~\"neuron_core_device_mem_.+_sum_bytes\"})",
                    "bytes", 12, 18, 12, legend="{{instance_id}}"))
dash = {"uid": "rl-grpo", "title": "RL (GRPO) on Trainium", "schemaVersion": 39, "version": 1, "refresh": "15s",
        "time": {"from": "now-3h", "to": "now"}, "panels": panels,
        "templating": {"list": [{"name": "run", "type": "query", "datasource": DS, "includeAll": True, "multi": True,
                                 "query": {"query": 'label_values(rl_step{job="rl"}, run)', "refId": "run"},
                                 "refresh": 2, "current": {"text": "All", "value": "$__all"}}]}}
with open("rl-grpo.json", "w") as f:
    json.dump(dash, f, indent=2)
    f.write("\n")
print("wrote rl-grpo.json")
