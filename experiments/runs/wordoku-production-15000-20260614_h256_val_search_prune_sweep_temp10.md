# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_val_search_prune_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam12 | 1486/1500 | 0.9907 | 1.0000 | 1.0000 | 0.9712 | 86.2487 | 0.0102 | `experiments/runs/wordoku-production-15000-20260614_h256_val_search_prune_sweep_temp10_reports/beam12.json` |
| beam16 | 1492/1500 | 0.9947 | 1.0000 | 1.0000 | 0.9835 | 90.8067 | 0.0107 | `experiments/runs/wordoku-production-15000-20260614_h256_val_search_prune_sweep_temp10_reports/beam16.json` |
| beam24 | 1497/1500 | 0.9980 | 1.0000 | 1.0000 | 0.9938 | 95.6860 | 0.0114 | `experiments/runs/wordoku-production-15000-20260614_h256_val_search_prune_sweep_temp10_reports/beam24.json` |
| beam32 | 1500/1500 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 98.0840 | 0.0117 | `experiments/runs/wordoku-production-15000-20260614_h256_val_search_prune_sweep_temp10_reports/beam32.json` |
