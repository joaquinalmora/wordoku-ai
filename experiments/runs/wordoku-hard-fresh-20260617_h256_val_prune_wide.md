# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 100
- Aggregate JSON: `experiments/runs/wordoku-hard-fresh-20260617_h256_val_prune_wide.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam32 | 100/100 | 1.0000 |  |  | 1.0000 | 205.0600 | 0.0256 | `experiments/runs/wordoku-hard-fresh-20260617_h256_val_prune_wide_reports/beam32.json` |
| beam64 | 100/100 | 1.0000 |  |  | 1.0000 | 216.3700 | 0.0273 | `experiments/runs/wordoku-hard-fresh-20260617_h256_val_prune_wide_reports/beam64.json` |
| beam128 | 100/100 | 1.0000 |  |  | 1.0000 | 217.8600 | 0.0288 | `experiments/runs/wordoku-hard-fresh-20260617_h256_val_prune_wide_reports/beam128.json` |
