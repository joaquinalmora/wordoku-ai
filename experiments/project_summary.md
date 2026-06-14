# Wordoku AI Project Summary

## Goal

Build a separate, reproducible ML research workspace for Wordoku without
copying production app source into the research repo. The production Swift app
remains the generator, validator, and deterministic-solver baseline. This repo
tests whether small ML models can help rank candidate values during solving.

## Data And Setup

- Raw generated export: `data/raw/generated_levels_20260613.jsonl`
- Fresh production export: `data/raw/wordoku-production-15000-20260614.jsonl`
- Puzzle records: 1059
- Difficulty mix: 353 easy, 353 medium, 353 hard
- Supervised examples: 50313 blank-cell examples
- Split by puzzle id:
  - Train: 847 puzzles, 40265 examples
  - Validation: 106 puzzles, 5021 examples
  - Test: 106 puzzles, 5027 examples

The held-out test split is reused for every final comparison. Generated data
and checkpoints are intentionally ignored by Git; small run logs, solve reports,
and dashboard files are tracked.

The fresh production export was prepared after the 97/106 champion:

- Puzzle records: 15000
- Difficulty mix: 5000 easy, 5000 medium, 5000 hard
- Supervised examples: 713055
- Split by puzzle id:
  - Train: 12000 puzzles, 570924 examples
  - Validation: 1500 puzzles, 71169 examples
  - Test: 1500 puzzles, 70962 examples

No model has been trained on the fresh production export yet.

## Methods

1. Data validation and preprocessing convert app-exported JSONL records into
   one supervised example per blank cell.
2. Baselines compare random value choice, random legal-candidate choice, and a
   dependency-free tiny softmax classifier.
3. PyTorch MLP training uses handcrafted board, selected-cell, row/column/box,
   and legal-candidate features with candidate-masked cross entropy.
4. Full-puzzle solving repeatedly picks the blank with the fewest legal
   candidates and asks the model to rank values.
5. Beam search uses model probabilities as path scores instead of trusting only
   top-1 predictions.
6. Validation failure mining replays correct solution paths and adds train-only
   examples from model-missed solver states.
7. Temperature calibration rescales ranked probabilities for beam search.
8. Board-aware CNN and constraint-graph models test more structured
   architectures against the same data and evaluator.
9. Wider-beam search settings are selected on validation before final test
   reporting.
10. Static dashboard generation summarizes training, solve sweeps, speed, and
   the current champion.
11. The side-by-side simulator generates replayable solver traces so model
   decisions can be inspected visually on the same puzzle.

## Key Results

| Method | Test accuracy | Greedy | Beam 4 | Beam 8 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Tiny softmax | 0.4667 | n/a | n/a | n/a | Transparent baseline |
| PyTorch MLP | 0.4878 | 63/106 | 76/106 | 87/106 | First strong model |
| MLP + validation failures | 0.4921 | 64/106 | 79/106 | 88/106 | Strong closed-loop baseline |
| h256 MLP + validation failures | 0.4864 | n/a | n/a | 90/106 | Wider trained MLP; beam 8 |
| h512 MLP + validation failures | 0.4762 | n/a | n/a | n/a | Failed beam-32 validation gate |
| MLP + rank-aware failures | 0.4846 | n/a | n/a | 87/106 | Did not beat champion |
| Board CNN | 0.4537 | 61/106 | 81/106 | 86/106 | Better beam-4 ranking, slower |
| Constraint graph | 0.4406 | 63/106 | 77/106 | 83/106 | Underfit first graph model |
| Champion: h256 MLP + failures + temp 1.5 + beam 32 | n/a | n/a | n/a | 97/106 | Best solve result |

The best current result is the h256 failure-augmented MLP with beam width 32,
max nodes 8000, and temperature 1.5:

- Solved: 97/106
- Solve rate: 0.9151
- Hard solve rate: 0.7500
- Average solve time: about 0.032 seconds per puzzle

The beam-32 setting was selected on validation, where it solved 106/106 puzzles
at temperature 1.5. On held-out test it solved 97/106, improving the previous
89/106 champion while remaining a valid model-guided search method.

A larger h512 MLP was trained after the h256 champion. It reached slightly
higher validation top-1 accuracy, but solved only 105/106 validation puzzles at
beam 32, so it was not promoted or used for held-out test tuning.

## Interpretation

The project’s main signal is that full-puzzle solve rate is more important than
single-cell top-1 accuracy. Beam search and calibration improved performance
more cleanly than the first structured architectures. The CNN and graph models
were useful negative/partial results: structure alone did not beat the MLP, but
the CNN’s beam-4 result suggests ranking quality can diverge from top-1
accuracy. The latest improvement came from a larger MLP and validation-selected
search budget, which improved solve rate more than single-cell accuracy.

## Current Champion

Use `wordoku-champion` or:

```bash
.venv/bin/python -m wordoku_ai.champion
```

This runs the current best known configuration:

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_model.pt`
- Test selector: `data/processed/generated_splits_20260613/test.jsonl`
- Strategy: beam search
- Beam width: 32
- Max nodes: 8000
- Temperature: 1.5
- Output: `experiments/champion_20260613.json`

## Visual Simulator

Use:

```bash
.venv/bin/python -m wordoku_ai.simulator data/raw/generated_levels_20260613.jsonl --output-dir experiments/simulator --puzzle-id ios-app-20260613-en-easy-0-v0-almsgiver --puzzle-id ios-app-20260613-en-medium-74-v0-furnished --puzzle-id ios-app-20260613-en-hard-15-v0-bleaching --device cpu
```

Output:

- Static viewer: `experiments/simulator/index.html`
- Embedded trace data: `experiments/simulator/simulator-data.js`
- JSON trace data: `experiments/simulator/simulator-data.json`

The checked-in demo includes 3 puzzles and 15 traces. The selected medium and
hard puzzles are intentionally diagnostic: older beam-8 model configurations
fail on at least one of them, while the h256 champion beam-32 configuration
solves both. The oracle/debug lane is labeled separately and is only for
inspecting the expected solution path.

## Next Manual Experiment

The h256 MLP plus wider validation-selected beam is the current historical
champion on the 2026-06-13 dataset. The immediate next step is to retrain the
same h256 recipe on the fresh 15000-record production export, select
temperature/beam settings on the new validation split only, and then run the new
test split once. After that, the next useful modeling experiment is
search-aware training rather than simply increasing hidden size again: add a
ranking/listwise loss or mine more validation failure states.
