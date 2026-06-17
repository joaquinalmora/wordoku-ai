# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_rank_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_rank020_val_prune_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam12 | 1489/1500 | 0.9927 | 1.0000 | 1.0000 | 0.9774 | 86.3893 | 0.0103 | `experiments/runs/wordoku-production-15000-20260614_h256_rank020_val_prune_sweep_temp10_reports/beam12.json` |
| beam16 | 1492/1500 | 0.9947 | 1.0000 | 1.0000 | 0.9835 | 90.8353 | 0.0108 | `experiments/runs/wordoku-production-15000-20260614_h256_rank020_val_prune_sweep_temp10_reports/beam16.json` |
| beam24 | 1498/1500 | 0.9987 | 1.0000 | 1.0000 | 0.9959 | 95.6793 | 0.0114 | `experiments/runs/wordoku-production-15000-20260614_h256_rank020_val_prune_sweep_temp10_reports/beam24.json` |
| beam32 | 1499/1500 | 0.9993 | 1.0000 | 1.0000 | 0.9979 | 98.1093 | 0.0117 | `experiments/runs/wordoku-production-15000-20260614_h256_rank020_val_prune_sweep_temp10_reports/beam32.json` |
