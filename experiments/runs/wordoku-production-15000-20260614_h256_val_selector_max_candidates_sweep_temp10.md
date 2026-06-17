# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_val_selector_max_candidates_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam12 | 5/1500 | 0.0033 | 0.0099 | 0.0000 | 0.0000 | 414.9947 | 0.0496 | `experiments/runs/wordoku-production-15000-20260614_h256_val_selector_max_candidates_sweep_temp10_reports/beam12.json` |
| beam16 | 7/1500 | 0.0047 | 0.0139 | 0.0000 | 0.0000 | 550.7107 | 0.0657 | `experiments/runs/wordoku-production-15000-20260614_h256_val_selector_max_candidates_sweep_temp10_reports/beam16.json` |
| beam24 | 7/1500 | 0.0047 | 0.0139 | 0.0000 | 0.0000 | 819.7507 | 0.0978 | `experiments/runs/wordoku-production-15000-20260614_h256_val_selector_max_candidates_sweep_temp10_reports/beam24.json` |
| beam32 | 10/1500 | 0.0067 | 0.0199 | 0.0000 | 0.0000 | 1085.5613 | 0.1294 | `experiments/runs/wordoku-production-15000-20260614_h256_val_selector_max_candidates_sweep_temp10_reports/beam32.json` |
