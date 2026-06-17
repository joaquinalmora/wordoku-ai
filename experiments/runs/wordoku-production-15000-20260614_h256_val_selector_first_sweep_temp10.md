# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_val_selector_first_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam12 | 197/1500 | 0.1313 | 0.3320 | 0.0470 | 0.0123 | 453.2913 | 0.0504 | `experiments/runs/wordoku-production-15000-20260614_h256_val_selector_first_sweep_temp10_reports/beam12.json` |
| beam16 | 231/1500 | 0.1540 | 0.3857 | 0.0607 | 0.0123 | 596.0813 | 0.0659 | `experiments/runs/wordoku-production-15000-20260614_h256_val_selector_first_sweep_temp10_reports/beam16.json` |
| beam24 | 271/1500 | 0.1807 | 0.4374 | 0.0861 | 0.0144 | 875.1780 | 0.0963 | `experiments/runs/wordoku-production-15000-20260614_h256_val_selector_first_sweep_temp10_reports/beam24.json` |
| beam32 | 313/1500 | 0.2087 | 0.4950 | 0.0978 | 0.0288 | 1147.2580 | 0.1258 | `experiments/runs/wordoku-production-15000-20260614_h256_val_selector_first_sweep_temp10_reports/beam32.json` |
