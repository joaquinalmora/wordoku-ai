# Solve Strategy Sweep

- Model: `experiments/torch_mlp_generated_20260613_model.pt`
- Records: 106
- Aggregate JSON: `experiments/runs/torch_mlp_generated_20260613_solve_sweep.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| greedy | 63/106 | 0.5943 | 0.9412 | 0.6250 | 0.1875 | 30.2830 | 0.0033 | `experiments/runs/torch_mlp_generated_20260613_solve_sweep_reports/greedy.json` |
| beam4 | 76/106 | 0.7170 | 1.0000 | 0.7750 | 0.3438 | 98.9057 | 0.0109 | `experiments/runs/torch_mlp_generated_20260613_solve_sweep_reports/beam4.json` |
| beam8 | 87/106 | 0.8208 | 1.0000 | 0.9000 | 0.5312 | 147.4245 | 0.0161 | `experiments/runs/torch_mlp_generated_20260613_solve_sweep_reports/beam8.json` |
