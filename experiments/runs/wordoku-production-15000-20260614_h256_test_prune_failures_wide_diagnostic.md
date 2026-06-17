# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 7
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_test_prune_failures_wide_diagnostic.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam32 | 0/7 | 0.0000 |  |  | 0.0000 | 627.2857 | 0.0816 | `experiments/runs/wordoku-production-15000-20260614_h256_test_prune_failures_wide_diagnostic_reports/beam32.json` |
| beam64 | 5/7 | 0.7143 |  |  | 0.7143 | 992.5714 | 0.1271 | `experiments/runs/wordoku-production-15000-20260614_h256_test_prune_failures_wide_diagnostic_reports/beam64.json` |
| beam128 | 7/7 | 1.0000 |  |  | 1.0000 | 1309.7143 | 0.1661 | `experiments/runs/wordoku-production-15000-20260614_h256_test_prune_failures_wide_diagnostic_reports/beam128.json` |
| beam256 | 7/7 | 1.0000 |  |  | 1.0000 | 1327.7143 | 0.1675 | `experiments/runs/wordoku-production-15000-20260614_h256_test_prune_failures_wide_diagnostic_reports/beam256.json` |
