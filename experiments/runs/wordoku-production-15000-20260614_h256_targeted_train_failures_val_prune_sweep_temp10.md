# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_targeted_train_failures_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_targeted_train_failures_val_prune_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam12 | 1477/1500 | 0.9847 | 1.0000 | 1.0000 | 0.9527 | 85.8533 | 0.0101 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_train_failures_val_prune_sweep_temp10_reports/beam12.json` |
| beam16 | 1491/1500 | 0.9940 | 1.0000 | 1.0000 | 0.9815 | 90.5687 | 0.0106 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_train_failures_val_prune_sweep_temp10_reports/beam16.json` |
| beam24 | 1497/1500 | 0.9980 | 1.0000 | 1.0000 | 0.9938 | 95.6833 | 0.0113 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_train_failures_val_prune_sweep_temp10_reports/beam24.json` |
| beam32 | 1499/1500 | 0.9993 | 1.0000 | 1.0000 | 0.9979 | 98.0553 | 0.0116 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_train_failures_val_prune_sweep_temp10_reports/beam32.json` |
