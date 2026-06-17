# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_val_prune_score_rank_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam12 | 1482/1500 | 0.9880 | 1.0000 | 1.0000 | 0.9630 | 86.1893 | 0.0101 | `experiments/runs/wordoku-production-15000-20260614_h256_val_prune_score_rank_sweep_temp10_reports/beam12.json` |
| beam16 | 1491/1500 | 0.9940 | 1.0000 | 1.0000 | 0.9815 | 91.0013 | 0.0107 | `experiments/runs/wordoku-production-15000-20260614_h256_val_prune_score_rank_sweep_temp10_reports/beam16.json` |
| beam24 | 1498/1500 | 0.9987 | 1.0000 | 1.0000 | 0.9959 | 95.7213 | 0.0113 | `experiments/runs/wordoku-production-15000-20260614_h256_val_prune_score_rank_sweep_temp10_reports/beam24.json` |
| beam32 | 1499/1500 | 0.9993 | 1.0000 | 1.0000 | 0.9979 | 98.1707 | 0.0117 | `experiments/runs/wordoku-production-15000-20260614_h256_val_prune_score_rank_sweep_temp10_reports/beam32.json` |
