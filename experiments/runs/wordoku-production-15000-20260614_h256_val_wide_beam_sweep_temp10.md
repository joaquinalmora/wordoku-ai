# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_val_wide_beam_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam48 | 1489/1500 | 0.9927 | 1.0000 | 1.0000 | 0.9774 | 325.5267 | 0.0347 | `experiments/runs/wordoku-production-15000-20260614_h256_val_wide_beam_sweep_temp10_reports/beam48.json` |
| beam64 | 1492/1500 | 0.9947 | 1.0000 | 1.0000 | 0.9835 | 360.5093 | 0.0380 | `experiments/runs/wordoku-production-15000-20260614_h256_val_wide_beam_sweep_temp10_reports/beam64.json` |
| beam96 | 1496/1500 | 0.9973 | 1.0000 | 1.0000 | 0.9918 | 407.8153 | 0.0428 | `experiments/runs/wordoku-production-15000-20260614_h256_val_wide_beam_sweep_temp10_reports/beam96.json` |
| beam128 | 1498/1500 | 0.9987 | 1.0000 | 1.0000 | 0.9959 | 440.2640 | 0.0460 | `experiments/runs/wordoku-production-15000-20260614_h256_val_wide_beam_sweep_temp10_reports/beam128.json` |
