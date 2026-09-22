# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_rank_production_20260614_model.pt`
- Records: 7
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_rank020_test_prune_failures_diagnostic.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam32 | 4/7 | 0.5714 |  |  | 0.5714 | 642.7143 | 0.0850 | `experiments/runs/wordoku-production-15000-20260614_h256_rank020_test_prune_failures_diagnostic_reports/beam32.json` |
| beam64 | 5/7 | 0.7143 |  |  | 0.7143 | 980.2857 | 0.1274 | `experiments/runs/wordoku-production-15000-20260614_h256_rank020_test_prune_failures_diagnostic_reports/beam64.json` |
| beam128 | 7/7 | 1.0000 |  |  | 1.0000 | 1311.2857 | 0.1677 | `experiments/runs/wordoku-production-15000-20260614_h256_rank020_test_prune_failures_diagnostic_reports/beam128.json` |
