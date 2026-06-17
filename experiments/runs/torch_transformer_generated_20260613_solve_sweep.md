# Solve Strategy Sweep

- Model: `experiments/torch_transformer_generated_20260613_model.pt`
- Records: 106
- Aggregate JSON: `experiments/runs/torch_transformer_generated_20260613_solve_sweep.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| greedy | 63/106 | 0.5943 | 1.0000 | 0.6500 | 0.0938 | 29.7547 | 0.0231 | `experiments/runs/torch_transformer_generated_20260613_solve_sweep_reports/greedy.json` |
| beam4 | 79/106 | 0.7453 | 1.0000 | 0.8250 | 0.3750 | 99.0755 | 0.0536 | `experiments/runs/torch_transformer_generated_20260613_solve_sweep_reports/beam4.json` |
| beam8 | 87/106 | 0.8208 | 1.0000 | 0.9000 | 0.5312 | 147.8585 | 0.0805 | `experiments/runs/torch_transformer_generated_20260613_solve_sweep_reports/beam8.json` |
