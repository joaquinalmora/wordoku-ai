# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 500
- Aggregate JSON: `experiments/runs/wordoku-hard-fresh-5000-20260617_h256_val_prune_wide.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam32 | 495/500 | 0.9900 |  |  | 0.9900 | 190.1740 | 0.0249 | `experiments/runs/wordoku-hard-fresh-5000-20260617_h256_val_prune_wide_reports/beam32.json` |
| beam64 | 498/500 | 0.9960 |  |  | 0.9960 | 204.4100 | 0.0269 | `experiments/runs/wordoku-hard-fresh-5000-20260617_h256_val_prune_wide_reports/beam64.json` |
| beam128 | 500/500 | 1.0000 |  |  | 1.0000 | 213.3720 | 0.0291 | `experiments/runs/wordoku-hard-fresh-5000-20260617_h256_val_prune_wide_reports/beam128.json` |
