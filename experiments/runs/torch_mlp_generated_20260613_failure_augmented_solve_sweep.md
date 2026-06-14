# Solve Strategy Sweep

- Model: `experiments/torch_mlp_generated_20260613_failure_augmented_model.pt`
- Records: 106
- Aggregate JSON: `experiments/runs/torch_mlp_generated_20260613_failure_augmented_solve_sweep.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| greedy | 64/106 | 0.6038 | 0.9412 | 0.6000 | 0.2500 | 30.7075 | 0.0034 | `experiments/runs/torch_mlp_generated_20260613_failure_augmented_solve_sweep_reports/greedy.json` |
| beam4 | 79/106 | 0.7453 | 1.0000 | 0.8000 | 0.4062 | 99.0566 | 0.0109 | `experiments/runs/torch_mlp_generated_20260613_failure_augmented_solve_sweep_reports/beam4.json` |
| beam8 | 88/106 | 0.8302 | 1.0000 | 0.8750 | 0.5938 | 147.4151 | 0.0160 | `experiments/runs/torch_mlp_generated_20260613_failure_augmented_solve_sweep_reports/beam8.json` |
