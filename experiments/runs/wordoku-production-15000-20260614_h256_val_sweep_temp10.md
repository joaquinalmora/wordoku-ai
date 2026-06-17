# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| greedy | 1011/1500 | 0.6740 | 0.9920 | 0.6986 | 0.3189 | 33.6073 | 0.0036 | `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_temp10_reports/greedy.json` |
| beam12 | 1412/1500 | 0.9413 | 1.0000 | 0.9843 | 0.8354 | 173.0840 | 0.0185 | `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_temp10_reports/beam12.json` |
| beam16 | 1436/1500 | 0.9573 | 1.0000 | 0.9922 | 0.8765 | 200.4653 | 0.0213 | `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_temp10_reports/beam16.json` |
| beam24 | 1465/1500 | 0.9767 | 1.0000 | 0.9961 | 0.9321 | 243.7700 | 0.0256 | `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_temp10_reports/beam24.json` |
| beam32 | 1481/1500 | 0.9873 | 1.0000 | 0.9980 | 0.9630 | 277.0933 | 0.0290 | `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_temp10_reports/beam32.json` |
