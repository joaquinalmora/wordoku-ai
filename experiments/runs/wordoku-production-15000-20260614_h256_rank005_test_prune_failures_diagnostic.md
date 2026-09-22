# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_rank005_production_20260614_model.pt`
- Records: 7
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_rank005_test_prune_failures_diagnostic.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam32 | 2/7 | 0.2857 |  |  | 0.2857 | 654.2857 | 0.0842 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_test_prune_failures_diagnostic_reports/beam32.json` |
| beam64 | 5/7 | 0.7143 |  |  | 0.7143 | 994.2857 | 0.1250 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_test_prune_failures_diagnostic_reports/beam64.json` |
| beam128 | 7/7 | 1.0000 |  |  | 1.0000 | 1309.0000 | 0.1628 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_test_prune_failures_diagnostic_reports/beam128.json` |
