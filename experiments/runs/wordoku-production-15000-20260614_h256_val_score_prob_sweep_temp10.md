# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_val_score_prob_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam12 | 1406/1500 | 0.9373 | 1.0000 | 0.9863 | 0.8210 | 173.4140 | 0.0186 | `experiments/runs/wordoku-production-15000-20260614_h256_val_score_prob_sweep_temp10_reports/beam12.json` |
| beam16 | 1427/1500 | 0.9513 | 1.0000 | 0.9941 | 0.8560 | 201.0127 | 0.0215 | `experiments/runs/wordoku-production-15000-20260614_h256_val_score_prob_sweep_temp10_reports/beam16.json` |
| beam24 | 1455/1500 | 0.9700 | 1.0000 | 0.9961 | 0.9115 | 244.7007 | 0.0259 | `experiments/runs/wordoku-production-15000-20260614_h256_val_score_prob_sweep_temp10_reports/beam24.json` |
| beam32 | 1472/1500 | 0.9813 | 1.0000 | 0.9961 | 0.9465 | 278.4167 | 0.0293 | `experiments/runs/wordoku-production-15000-20260614_h256_val_score_prob_sweep_temp10_reports/beam32.json` |
