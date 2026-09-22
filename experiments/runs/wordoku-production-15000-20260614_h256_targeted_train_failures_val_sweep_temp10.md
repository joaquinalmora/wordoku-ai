# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_targeted_train_failures_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_targeted_train_failures_val_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| greedy | 1020/1500 | 0.6800 | 0.9881 | 0.7260 | 0.3128 | 33.7440 | 0.0037 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_train_failures_val_sweep_temp10_reports/greedy.json` |
| beam12 | 1413/1500 | 0.9420 | 1.0000 | 0.9902 | 0.8313 | 173.0973 | 0.0190 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_train_failures_val_sweep_temp10_reports/beam12.json` |
| beam16 | 1429/1500 | 0.9527 | 1.0000 | 0.9941 | 0.8601 | 200.4287 | 0.0222 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_train_failures_val_sweep_temp10_reports/beam16.json` |
| beam24 | 1453/1500 | 0.9687 | 1.0000 | 0.9961 | 0.9074 | 243.6593 | 0.0264 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_train_failures_val_sweep_temp10_reports/beam24.json` |
| beam32 | 1469/1500 | 0.9793 | 1.0000 | 0.9980 | 0.9383 | 277.1187 | 0.0296 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_train_failures_val_sweep_temp10_reports/beam32.json` |
