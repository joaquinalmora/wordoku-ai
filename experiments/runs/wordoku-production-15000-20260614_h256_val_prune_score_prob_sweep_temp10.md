# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_val_prune_score_prob_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam12 | 1480/1500 | 0.9867 | 1.0000 | 1.0000 | 0.9588 | 86.1740 | 0.0101 | `experiments/runs/wordoku-production-15000-20260614_h256_val_prune_score_prob_sweep_temp10_reports/beam12.json` |
| beam16 | 1488/1500 | 0.9920 | 1.0000 | 1.0000 | 0.9753 | 90.8480 | 0.0106 | `experiments/runs/wordoku-production-15000-20260614_h256_val_prune_score_prob_sweep_temp10_reports/beam16.json` |
| beam24 | 1495/1500 | 0.9967 | 1.0000 | 1.0000 | 0.9897 | 95.7753 | 0.0113 | `experiments/runs/wordoku-production-15000-20260614_h256_val_prune_score_prob_sweep_temp10_reports/beam24.json` |
| beam32 | 1496/1500 | 0.9973 | 1.0000 | 1.0000 | 0.9918 | 98.1840 | 0.0115 | `experiments/runs/wordoku-production-15000-20260614_h256_val_prune_score_prob_sweep_temp10_reports/beam32.json` |
