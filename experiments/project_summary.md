# Wordoku AI Project Summary

## Goal

Build a separate, reproducible ML research workspace for Wordoku without
copying production app source into the research repo. The production Swift app
remains the generator, validator, and deterministic-solver baseline. This repo
tests whether small ML models can help rank candidate values during solving.

## Data And Setup

- Raw generated export: `data/raw/generated_levels_20260613.jsonl`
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
9. Static dashboard generation summarizes training, solve sweeps, speed, and
   the current champion.

## Key Results

| Method | Test accuracy | Greedy | Beam 4 | Beam 8 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Tiny softmax | 0.4667 | n/a | n/a | n/a | Transparent baseline |
| PyTorch MLP | 0.4878 | 63/106 | 76/106 | 87/106 | First strong model |
| MLP + validation failures | 0.4921 | 64/106 | 79/106 | 88/106 | Best trained model |
| MLP + rank-aware failures | 0.4846 | n/a | n/a | 87/106 | Did not beat champion |
| Board CNN | 0.4537 | 61/106 | 81/106 | 86/106 | Better beam-4 ranking, slower |
| Constraint graph | 0.4406 | 63/106 | 77/106 | 83/106 | Underfit first graph model |
| Champion: MLP + failures + temp 1.5 | n/a | n/a | n/a | 89/106 | Best solve result |

The best current result is the failure-augmented MLP with beam width 8 and
temperature 1.5:

- Solved: 89/106
- Solve rate: 0.8396
- Hard solve rate: 0.5938
- Average solve time: about 0.0169 seconds per puzzle

## Interpretation

The project’s main signal is that full-puzzle solve rate is more important than
single-cell top-1 accuracy. Beam search and calibration improved performance
more cleanly than the first structured architectures. The CNN and graph models
were useful negative/partial results: structure alone did not beat the MLP, but
the CNN’s beam-4 result suggests ranking quality can diverge from top-1
accuracy.

## Current Champion

Use `wordoku-champion` or:

```bash
.venv/bin/python -m wordoku_ai.champion
```

This runs the current best known configuration:

- Model: `experiments/torch_mlp_generated_20260613_failure_augmented_model.pt`
- Test selector: `data/processed/generated_splits_20260613/test.jsonl`
- Strategy: beam search
- Beam width: 8
- Max nodes: 2000
- Temperature: 1.5
- Output: `experiments/champion_20260613.json`

## Next Manual Experiment

The rank-aware retrain was tested and did not beat the champion. The next useful
manual experiment is a larger rank-mining pass, likely from more validation
states or a richer loss that weights weak-rank examples rather than appending a
small number of extra rows.
