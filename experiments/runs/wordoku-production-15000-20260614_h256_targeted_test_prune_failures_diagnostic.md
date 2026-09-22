# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_targeted_train_failures_production_20260614_model.pt`
- Records: 7
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_targeted_test_prune_failures_diagnostic.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam32 | 1/7 | 0.1429 |  |  | 0.1429 | 648.7143 | 0.0830 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_test_prune_failures_diagnostic_reports/beam32.json` |
| beam64 | 5/7 | 0.7143 |  |  | 0.7143 | 987.8571 | 0.1252 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_test_prune_failures_diagnostic_reports/beam64.json` |
| beam128 | 7/7 | 1.0000 |  |  | 1.0000 | 1309.7143 | 0.1643 | `experiments/runs/wordoku-production-15000-20260614_h256_targeted_test_prune_failures_diagnostic_reports/beam128.json` |
