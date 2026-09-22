# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_rank_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_rank_val_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| greedy | 1034/1500 | 0.6893 | 0.9901 | 0.7299 | 0.3354 | 34.1993 | 0.0037 | `experiments/runs/wordoku-production-15000-20260614_h256_rank_val_sweep_temp10_reports/greedy.json` |
| beam12 | 1415/1500 | 0.9433 | 1.0000 | 0.9863 | 0.8395 | 173.0680 | 0.0186 | `experiments/runs/wordoku-production-15000-20260614_h256_rank_val_sweep_temp10_reports/beam12.json` |
| beam16 | 1437/1500 | 0.9580 | 1.0000 | 0.9902 | 0.8807 | 200.5087 | 0.0215 | `experiments/runs/wordoku-production-15000-20260614_h256_rank_val_sweep_temp10_reports/beam16.json` |
| beam24 | 1466/1500 | 0.9773 | 1.0000 | 0.9941 | 0.9362 | 243.8513 | 0.0259 | `experiments/runs/wordoku-production-15000-20260614_h256_rank_val_sweep_temp10_reports/beam24.json` |
| beam32 | 1478/1500 | 0.9853 | 1.0000 | 0.9980 | 0.9568 | 277.3353 | 0.0293 | `experiments/runs/wordoku-production-15000-20260614_h256_rank_val_sweep_temp10_reports/beam32.json` |
