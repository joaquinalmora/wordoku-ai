# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_rank005_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_rank005_val_prune_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| beam12 | 1491/1500 | 0.9940 | 1.0000 | 1.0000 | 0.9815 | 86.0820 | 0.0101 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_val_prune_sweep_temp10_reports/beam12.json` |
| beam16 | 1495/1500 | 0.9967 | 1.0000 | 1.0000 | 0.9897 | 90.9133 | 0.0107 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_val_prune_sweep_temp10_reports/beam16.json` |
| beam24 | 1497/1500 | 0.9980 | 1.0000 | 1.0000 | 0.9938 | 95.7060 | 0.0113 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_val_prune_sweep_temp10_reports/beam24.json` |
| beam32 | 1499/1500 | 0.9993 | 1.0000 | 1.0000 | 0.9979 | 98.1793 | 0.0116 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_val_prune_sweep_temp10_reports/beam32.json` |
