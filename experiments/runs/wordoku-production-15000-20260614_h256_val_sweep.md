# Solve Strategy Sweep

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Records: 1500
- Aggregate JSON: `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| greedy | 1011/1500 | 0.6740 | 0.9920 | 0.6986 | 0.3189 | 33.6073 | 0.0037 | `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_reports/greedy.json` |
| beam12 | 1410/1500 | 0.9400 | 1.0000 | 0.9863 | 0.8292 | 173.1413 | 0.0188 | `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_reports/beam12.json` |
| beam16 | 1434/1500 | 0.9560 | 1.0000 | 0.9941 | 0.8704 | 200.6200 | 0.0216 | `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_reports/beam16.json` |
| beam24 | 1465/1500 | 0.9767 | 1.0000 | 0.9961 | 0.9321 | 243.9687 | 0.0262 | `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_reports/beam24.json` |
| beam32 | 1480/1500 | 0.9867 | 1.0000 | 0.9980 | 0.9609 | 277.4727 | 0.0299 | `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_reports/beam32.json` |
