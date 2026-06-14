# Solve Strategy Sweep

- Model: `experiments/torch_constraint_graph_generated_20260613_model.pt`
- Records: 106
- Aggregate JSON: `experiments/runs/torch_constraint_graph_generated_20260613_solve_sweep.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| greedy | 63/106 | 0.5943 | 0.9412 | 0.6500 | 0.1562 | 29.8208 | 0.0077 | `experiments/runs/torch_constraint_graph_generated_20260613_solve_sweep_reports/greedy.json` |
| beam4 | 77/106 | 0.7264 | 1.0000 | 0.8000 | 0.3438 | 99.1038 | 0.0252 | `experiments/runs/torch_constraint_graph_generated_20260613_solve_sweep_reports/beam4.json` |
| beam8 | 83/106 | 0.7830 | 1.0000 | 0.8500 | 0.4688 | 147.4811 | 0.0370 | `experiments/runs/torch_constraint_graph_generated_20260613_solve_sweep_reports/beam8.json` |
