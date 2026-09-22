# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_rank005_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_rank005_val_sweep_temp10.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| greedy | 1018/1500 | 0.6787 | 0.9920 | 0.7182 | 0.3128 | 33.7913 | 0.0037 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_val_sweep_temp10_reports/greedy.json` |
| beam12 | 1431/1500 | 0.9540 | 1.0000 | 0.9902 | 0.8683 | 173.1680 | 0.0188 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_val_sweep_temp10_reports/beam12.json` |
| beam16 | 1452/1500 | 0.9680 | 1.0000 | 0.9941 | 0.9074 | 200.6247 | 0.0216 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_val_sweep_temp10_reports/beam16.json` |
| beam24 | 1466/1500 | 0.9773 | 1.0000 | 0.9961 | 0.9342 | 243.9700 | 0.0261 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_val_sweep_temp10_reports/beam24.json` |
| beam32 | 1477/1500 | 0.9847 | 1.0000 | 0.9980 | 0.9547 | 277.4960 | 0.0295 | `experiments/runs/wordoku-production-15000-20260614_h256_rank005_val_sweep_temp10_reports/beam32.json` |
