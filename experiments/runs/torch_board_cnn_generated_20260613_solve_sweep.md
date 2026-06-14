# Solve Strategy Sweep

- Model: `experiments/torch_board_cnn_generated_20260613_model.pt`
- Records: 106
- Aggregate JSON: `experiments/runs/torch_board_cnn_generated_20260613_solve_sweep.json`

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| greedy | 61/106 | 0.5755 | 0.9412 | 0.5750 | 0.1875 | 29.5472 | 0.0106 | `experiments/runs/torch_board_cnn_generated_20260613_solve_sweep_reports/greedy.json` |
| beam4 | 81/106 | 0.7642 | 1.0000 | 0.8250 | 0.4375 | 99.0472 | 0.0344 | `experiments/runs/torch_board_cnn_generated_20260613_solve_sweep_reports/beam4.json` |
| beam8 | 86/106 | 0.8113 | 1.0000 | 0.9000 | 0.5000 | 147.1509 | 0.0510 | `experiments/runs/torch_board_cnn_generated_20260613_solve_sweep_reports/beam8.json` |
