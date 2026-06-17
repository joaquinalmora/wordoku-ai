# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_val_score_rank_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam12 | 1337/1500 | 0.8913 | 1.0000 | 0.9687 | 0.6975 | 172.1933 | 0.0185 | `experiments/runs/wordoku-production-15000-20260614_h256_val_score_rank_sweep_temp10_reports/beam12.json` |
| beam16 | 1369/1500 | 0.9127 | 1.0000 | 0.9863 | 0.7449 | 199.4693 | 0.0214 | `experiments/runs/wordoku-production-15000-20260614_h256_val_score_rank_sweep_temp10_reports/beam16.json` |
| beam24 | 1422/1500 | 0.9480 | 1.0000 | 0.9941 | 0.8457 | 242.8973 | 0.0258 | `experiments/runs/wordoku-production-15000-20260614_h256_val_score_rank_sweep_temp10_reports/beam24.json` |
| beam32 | 1439/1500 | 0.9593 | 1.0000 | 0.9961 | 0.8786 | 276.3780 | 0.0292 | `experiments/runs/wordoku-production-15000-20260614_h256_val_score_rank_sweep_temp10_reports/beam32.json` |
