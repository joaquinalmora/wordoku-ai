# wordoku-ai

`wordoku-ai` is a separate ML and research workspace for experiments based on puzzles exported from the production Wordoku iOS app.

This repository intentionally stays separate from the app repo. The iOS app owns puzzle generation, gameplay, deterministic solving, and production code. This project will later consume exported puzzle datasets without copying app source code or adding ML code to the app.

## Planned data flow

1. The Wordoku app exports generated puzzles as JSONL.
2. Raw exports are placed in `data/raw/`.
3. Lightweight preprocessing writes derived research-ready files to `data/processed/`.
4. Experiments load those datasets, run baselines, train models, and evaluate failure cases.

Only a tiny manual sample fixture is included at `data/raw/sample_levels.jsonl`.
The current local generated export is `data/raw/generated_levels_20260613.jsonl`.
A larger fresh production export is available locally at
`data/raw/wordoku-production-15000-20260614.jsonl`.

## Initial research scope

The first experiment will be small and supervised:

> Given a Wordoku puzzle and one selected empty cell, predict the correct value for that cell.

This keeps the first ML problem narrow enough to validate the dataset format, loaders, evaluation code, and baseline comparisons before attempting larger puzzle-solving models.

## Baseline

The deterministic Wordoku solver from the production app remains the 100% correctness baseline. ML experiments should be compared against that standard, not treated as a replacement for the production solver.

## Local verification

Use `python3` from the repository root:

```bash
python3 -m pytest
python3 -m wordoku_ai.data data/raw/sample_levels.jsonl
python3 -m wordoku_ai.baseline data/raw/sample_levels.jsonl --trials 100
python3 -m wordoku_ai.preprocess data/raw/sample_levels.jsonl data/processed/sample_examples.jsonl
python3 -m wordoku_ai.split data/processed/sample_examples.jsonl data/processed/splits --seed 7
python3 -m wordoku_ai.train data/processed/splits --model-path experiments/tiny_softmax_sample_model.json
```

The `wordoku_ai.data` command validates exported JSONL records. The
`wordoku_ai.baseline` command runs simple non-neural sanity-check baselines
against the same records. The `wordoku_ai.preprocess` command converts raw
records into supervised JSONL examples for the first value-prediction model.
The `wordoku_ai.split` command creates train/validation/test files split by
`puzzle_id` to avoid leakage. The `wordoku_ai.train` command trains a tiny
dependency-free, constraint-aware softmax classifier and reports split
accuracy against legal-random baseline stats.

For the PyTorch MLP experiment, create the local virtual environment and install
the optional torch extra:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,torch]'
.venv/bin/python -m pytest
.venv/bin/python -m wordoku_ai.train_torch data/processed/generated_splits_20260613 --model-path experiments/torch_mlp_generated_20260613_model.pt --run-log-path experiments/runs/torch_mlp_generated_20260613.json --epochs 10 --batch-size 256 --hidden-size 128 --learning-rate 0.001 --device cpu --seed 0
.venv/bin/python -m wordoku_ai.train_board data/processed/generated_splits_20260613 --model-path experiments/torch_board_cnn_generated_20260613_model.pt --run-log-path experiments/runs/torch_board_cnn_generated_20260613.json --live-report-path experiments/reports/index.html --epochs 10 --batch-size 256 --hidden-size 64 --learning-rate 0.001 --device cpu --seed 0
.venv/bin/python -m wordoku_ai.train_graph data/processed/generated_splits_20260613 --model-path experiments/torch_constraint_graph_generated_20260613_model.pt --run-log-path experiments/runs/torch_constraint_graph_generated_20260613.json --live-report-path experiments/reports/index.html --epochs 10 --batch-size 256 --hidden-size 64 --message-steps 2 --learning-rate 0.001 --device cpu --seed 0
.venv/bin/python -m wordoku_ai.solve_sweep data/raw/generated_levels_20260613.jsonl --ids-from-examples data/processed/generated_splits_20260613/test.jsonl --model-path experiments/torch_mlp_generated_20260613_model.pt --output-path experiments/runs/torch_mlp_generated_20260613_solve_sweep.json --markdown-path experiments/runs/torch_mlp_generated_20260613_solve_sweep.md --reports-dir experiments/runs/torch_mlp_generated_20260613_solve_sweep_reports --config greedy --config beam:4:1000 --config beam:8:2000 --device cpu
.venv/bin/python -m wordoku_ai.solve_sweep data/raw/generated_levels_20260613.jsonl --ids-from-examples data/processed/generated_splits_20260613/test.jsonl --model-path experiments/torch_mlp_generated_20260613_failure_augmented_model.pt --output-path experiments/runs/torch_mlp_generated_20260613_failure_augmented_temp15_solve_sweep.json --markdown-path experiments/runs/torch_mlp_generated_20260613_failure_augmented_temp15_solve_sweep.md --reports-dir experiments/runs/torch_mlp_generated_20260613_failure_augmented_temp15_solve_sweep_reports --config beam:8:2000 --temperature 1.5 --device cpu
.venv/bin/python -m wordoku_ai.mine_failures data/raw/generated_levels_20260613.jsonl --model-path experiments/torch_mlp_generated_20260613_model.pt --failure-report-path experiments/runs/torch_mlp_generated_20260613_val_beam8_report.json --output-path data/processed/generated_failure_examples_20260613_val.jsonl --augment-splits-dir data/processed/generated_splits_20260613 --augmented-output-dir data/processed/generated_splits_20260613_failure_augmented --device cpu
.venv/bin/python -m wordoku_ai.train_torch data/processed/generated_splits_20260613_failure_augmented --model-path experiments/torch_mlp_h256_e20_failure_augmented_model.pt --run-log-path experiments/runs/torch_mlp_h256_e20_failure_augmented.json --live-report-path experiments/reports/index.html --epochs 20 --batch-size 256 --hidden-size 256 --learning-rate 0.001 --device cpu --seed 0
.venv/bin/python -m wordoku_ai.champion
.venv/bin/python -m wordoku_ai.report experiments/runs --output-path experiments/reports/index.html
.venv/bin/python -m wordoku_ai.simulator data/raw/generated_levels_20260613.jsonl --output-dir experiments/simulator --puzzle-id ios-app-20260613-en-easy-0-v0-almsgiver --puzzle-id ios-app-20260613-en-medium-74-v0-furnished --puzzle-id ios-app-20260613-en-hard-15-v0-bleaching --device cpu
```

For a lightweight live training view, pass a report path to the trainer:

```bash
.venv/bin/python -m wordoku_ai.train_torch data/processed/generated_splits_20260613 --model-path experiments/torch_mlp_live_model.pt --run-log-path experiments/runs/torch_mlp_live.json --live-report-path experiments/reports/live.html --epochs 10 --batch-size 256 --hidden-size 128 --learning-rate 0.001 --device cpu --seed 0
```

The trainer updates the run JSON and the HTML report after each epoch. Open the
HTML file in a browser while training is running to watch epoch progress, loss,
validation accuracy, and the latest solve-sweep comparisons.

The simulator writes a static side-by-side replay dashboard to
`experiments/simulator/index.html`. It compares replayable solver traces across
model/checkpoint configurations on the same puzzles.

## Next ML milestone

For a new real JSONL batch, validate it and run the baseline command before
training any model. The first model for each dataset should be tiny:

1. Convert each record into supervised examples with
   `wordoku_ai.preprocess`.
2. Split by puzzle id into train/validation/test sets with `wordoku_ai.split`.
3. Train a small baseline classifier that predicts one of nine zero-based
   values with `wordoku_ai.train`.
4. Train the optional PyTorch MLP with `wordoku_ai.train_torch`.
5. Train the board-aware PyTorch CNN with `wordoku_ai.train_board`.
6. Train the constraint-graph PyTorch model with `wordoku_ai.train_graph`.
7. Evaluate full-puzzle solve behavior with `wordoku_ai.solve_eval` and
   `wordoku_ai.solve_sweep`.
8. Run calibration sweeps with `wordoku_ai.solve_sweep --temperature`.
9. Mine weak-rank validation states with `wordoku_ai.mine_failures --min-true-rank`.
10. Generate an experiment dashboard with `wordoku_ai.report`.
11. Record the current champion with `wordoku_ai.champion`.
12. Compare accuracy against the random baselines and the production
   deterministic solver.

For the fresh 15000-record production export, preprocessing and splitting have
already been run:

```bash
python3 -m wordoku_ai.preprocess data/raw/wordoku-production-15000-20260614.jsonl data/processed/wordoku-production-15000-20260614_examples.jsonl
python3 -m wordoku_ai.split data/processed/wordoku-production-15000-20260614_examples.jsonl data/processed/wordoku-production-15000-20260614_splits --seed 7
```

The next run should train on
`data/processed/wordoku-production-15000-20260614_splits`, select solver
settings on that dataset's validation split, and reserve its test split for the
final selected configuration.

This is intentionally a narrow milestone. It proves the data contract,
labeling, evaluation, and experiment loop before larger solving models or
diffusion-style experiments.

## Repository layout

```text
wordoku-ai/
  data/
    raw/          # Future JSON/JSONL exports from the app; gitignored except placeholders.
    processed/    # Future derived datasets; gitignored except placeholders.
  experiments/    # Lightweight experiment configs/results notes and run logs; no checkpoints.
  notebooks/      # Exploratory notebooks; keep small and avoid heavy code.
  src/wordoku_ai/ # Dataset loading and baseline utilities.
```

## Current status

- No diffusion experiments yet.
- Manual sample fixture exists at `data/raw/sample_levels.jsonl`.
- Local generated export exists at `data/raw/generated_levels_20260613.jsonl`.
- Fresh production export exists at
  `data/raw/wordoku-production-15000-20260614.jsonl`.
- Preprocessing creates one supervised example per blank cell.
- Splitting keeps all examples for one puzzle id in exactly one split.
- A tiny standard-library softmax classifier can train on processed splits.
- A small optional PyTorch MLP can train on the same split files.
- A small optional board-aware PyTorch CNN can train on the same split files and
  can be evaluated by the same solve sweep commands.
- A small optional constraint-graph PyTorch model can train on the same split
  files and evaluate through the same solve sweep commands.
- PyTorch training writes structured JSON run logs under `experiments/runs/`.
- Full-puzzle model-guided solve evaluation writes JSON reports under
  `experiments/runs/`.
- Solve strategy sweeps write aggregate JSON, per-strategy reports, and
  Markdown comparison tables under `experiments/runs/`.
- Failure-state mining can turn validation solve misses into extra train-only
  supervised examples for controlled retraining experiments.
- Rank-aware mining records true-rank and margin metadata for search-aware
  retraining experiments.
- Solve sweeps support temperature scaling for beam-search calibration.
- `wordoku_ai.champion` records the current best reproducible solver config in
  `experiments/champion_20260613.json`. The current champion is the h256
  failure-augmented MLP with temperature 1.5, beam width 32, and max nodes 8000;
  it solves 97/106 held-out test puzzles.
- `wordoku_ai.report` generates a static experiment dashboard at
  `experiments/reports/index.html`, and `wordoku_ai.train_torch` can refresh a
  live HTML report after each epoch.
- `wordoku_ai.simulator` generates a static side-by-side model replay dashboard
  at `experiments/simulator/index.html`.
- The generated 2026-06-13 run is summarized in
  `experiments/generated_20260613_summary.md`.
- A concise project summary is available at `experiments/project_summary.md`.
- The fresh 15000-record production dataset stop point is summarized in
  `experiments/production_20260614_dataset_summary.md`.
- Pytest coverage exists for data validation, baseline behavior, and
  preprocessing, splitting, and training.
- No large files or checkpoints.
- No copied Wordoku app source code.
