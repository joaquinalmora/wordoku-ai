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

The production-15000 h256 failure-augmented run has since been completed:

- Failure-mining source report:
  `experiments/runs/wordoku-production-15000-20260614_val_beam8_solve_report.json`
  (beam8, max_nodes 2000, 1314/1500 solved, solve_rate 0.876)
- Failure examples:
  `data/processed/wordoku-production-15000-20260614_failure_examples_val.jsonl`
  (186 records, 600 examples)
- Augmented split:
  `data/processed/wordoku-production-15000-20260614_splits_failure_augmented`
  (train 571524 examples)
- Training command:
  `.venv/bin/python -m wordoku_ai.train_torch data/processed/wordoku-production-15000-20260614_splits_failure_augmented --model-path experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt --run-log-path experiments/runs/torch_mlp_h256_e20_failure_augmented_production_20260614.json --live-report-path experiments/reports/production_20260614_h256_live.html --epochs 20 --batch-size 256 --hidden-size 256 --learning-rate 0.001 --device cpu --seed 0`
- Training result: complete; best_epoch 11; best_val_accuracy 0.5961443887085669;
  total_train_seconds 650.4668687079975; supervised accuracy train 0.6604167104093617 / val 0.5961443887085669 / test 0.601716411600575
- Validation sweeps:
  `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep.json`
  (temperature 1.5, best beam32 solved 1480/1500, solve_rate 0.9866666666666667)
  and `experiments/runs/wordoku-production-15000-20260614_h256_val_sweep_temp10.json`
  (temperature 1.0, best beam32 solved 1481/1500, solve_rate 0.9873333333333333)
- Selected config: temperature 1.0, beam_width 32, max_nodes 8000
- Final held-out test run:
  `experiments/runs/wordoku-production-15000-20260614_h256_test_final_beam32_temp10.json`
  and `.md` (1453/1500 solved, solve_rate 0.9686666666666667; easy 1.0,
  medium 1.0, hard 0.9050505050505051; stuck_no_candidates 47)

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

The current best recorded solver config is `experiments/champion_20260617.json`.
It uses the same production-15000 h256 failure-augmented checkpoint as the prior
champions, but changes the solver policy to adaptive pruned beam search:
beam32 first, then beam64, then beam128 only if earlier attempts fail.

Configuration:

- Model: `experiments/torch_mlp_h256_e20_failure_augmented_production_20260614_model.pt`
- Training run: `experiments/runs/torch_mlp_h256_e20_failure_augmented_production_20260614.json`
- Test selector: `data/processed/wordoku-production-15000-20260614_splits/test.jsonl`
- Strategy: adaptive beam search
- Attempts: beam32/max_nodes 8000, then beam64/max_nodes 16000, then
  beam128/max_nodes 32000
- Temperature: 1.0
- Prune contradictions: true
- Cell selector: MRV
- Score mode: log probability
- Output: `experiments/champion_20260617.json`
- Result: 1500/1500 held-out production test puzzles solved, solve_rate 1.0
- Fallback usage: beam64 was attempted on 7 records; beam128 was attempted on 2 records.

The previous production champion remains recorded at
`experiments/champion_20260616.json`; it used the same model with fixed pruned
beam32 and solved 1493/1500 held-out production test puzzles. The earlier
`experiments/champion_20260614.json` used the same model without contradiction
pruning and solved 1453/1500 held-out production test puzzles.

Adaptive policy evidence is recorded in
`experiments/solver_policy_adaptive_20260617.json`. It keeps the same model and
pruned MRV/log-prob solver family, but uses adaptive beam attempts
`adaptive:32:8000,64:16000,128:32000`. On the larger fresh generated hard
validation split it solved 500/500 puzzles at 206.144 average model calls,
recovering the 5 fixed beam32 failures while costing less than always running
beam128. It was then formally evaluated once on the production held-out split and
promoted in `experiments/champion_20260617.json`.

The historical 2026-06-13 champion can still be reproduced with
`wordoku-champion` or:

```bash
.venv/bin/python -m wordoku_ai.champion
```

That default command runs the old generated-dataset configuration:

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

The h256 MLP retraining milestone on the production-15000 export is complete.
The best current recorded solver remains the production champion above.

Validation reports are now treated as reporting/comparison only. For any new
targeted mining pass, use train-only or generated-dataset outcome reports plus
train-split example IDs, mine failure states from the baseline, append them to
train, and evaluate a separate challenger before considering any held-out test
rerun.

Validation-only sweep comparisons suggest the champion is complemented by a
small set of nearby rank-weighted variants rather than a completely new model
family. The current lesson is not to blindly keep training the same champion
recipe; the useful next step is targeted failure mining, disagreement-focused
Arena review, and a disciplined validation gate before any held-out test rerun.

That targeted train-only mining pass has now been run:

- Train-only beam32 outcome reports:
  - Champion: 11767/12000 solved, 233 misses.
  - Rank 0.20: 11791/12000 solved, 209 misses.
  - Rank 0.05: 11787/12000 solved, 213 misses.
  - Report-only union across the three: 11895/12000 solved, +128 over champion;
    105 train puzzles were missed by all three.
- Target selection used train split IDs only:
  - 233 champion train misses.
  - 128 champion misses helped by a rank model.
  - 105 none-solved train puzzles.
  - 272 solved/status/fill disagreements.
  - 357 unique train-only target puzzles after union.
- Mining command output:
  `data/processed/wordoku-production-15000-20260614_targeted_failure_examples_train.jsonl`
  with 1094 examples.
- Augmented split:
  `data/processed/wordoku-production-15000-20260614_splits_targeted_failures_train`
  with 572018 train examples.
- Targeted h256 challenger:
  `experiments/torch_mlp_h256_e20_targeted_train_failures_production_20260614_model.pt`
  from `experiments/runs/torch_mlp_h256_e20_targeted_train_failures_production_20260614.json`.
  It reached best_epoch 15, best_val_accuracy 0.5965799716168556, and validation
  solve sweep best beam32 1469/1500, below the champion's 1481/1500.

Conclusion: the targeted train-only challenger recovered 5 champion validation
misses but regressed on 17 champion-solved validation puzzles, so it is useful
for Arena/debugging but not a replacement champion. No held-out test rerun should
be performed for this model.

The follow-up bottleneck investigation found that the next gain came from search
policy rather than retraining. Solver ablations on the fixed champion model
showed:

- Immediate contradiction pruning: beam32 solved 1500/1500 validation puzzles
  and reduced average validation model calls from about 277.09 to 98.08.
- Wider unpruned beams helped monotonically but were less efficient: beam128
  solved 1498/1500 validation puzzles with about 440.26 average model calls.
- Naive cell selectors were not viable on full validation: `first` solved only
  313/1500 at beam32 and `max_candidates` solved 10/1500.
- `top_confidence` solved a limited 300-record validation slice but was too slow
  for the full sweep as implemented.
- Alternative score modes were worse than log-probability scoring. With pruning,
  rank scoring solved 1499/1500 at beam32 and probability-sum scoring solved
  1496/1500.

The selected pruned beam32 policy was then evaluated once on the held-out test
split and solved 1493/1500 puzzles, leaving 7 hard puzzles with
`contradiction_pruned` status.

Post-pruning challenger checks did not justify a cascade on the current
validation split:

- Champion pruned beam32: 1500/1500 validation solved.
- Rank020 pruned beam32: 1499/1500 validation solved; missed
  `wordoku-hard-000182`.
- Rank005 pruned beam32: 1499/1500 validation solved; missed
  `wordoku-hard-001431`.
- Targeted-failure challenger pruned beam32: 1499/1500 validation solved;
  missed `wordoku-hard-000050`.

Diagnostic-only reruns on the 7 remaining held-out failures show the residual
problem is still search-width/path-ordering related: the fixed champion with
pruning solved 5/7 at beam64 and 7/7 at beam128 on those 7 failures. This is
useful evidence, but it is not a new selected policy because it was measured on
held-out failures after the official test run. The selector file is
`data/processed/wordoku-production-15000-20260614_pruned_test_failures_ids.jsonl`.

The next useful experiment is therefore not blind retraining. Use train-only or
fresh generated hard puzzles to test an adaptive pruned beam policy, a smarter
move-ordering heuristic, or a learned move scorer before touching held-out test
again. Cascade/ensemble work should wait until there is validation/train evidence
that a fallback improves over the already-perfect pruned validation result.

Fresh hard-puzzle follow-up: generated `data/raw/wordoku-hard-fresh-20260617.jsonl`
from the Wordoku app exporter, filtered to 1000 hard puzzles, and split it into
800 train / 100 validation / 100 test records. On the fresh hard validation split,
the current champion with pruned beam32 solved 100/100. Wider pruned beams also
solved 100/100 but were slightly more expensive: beam32 averaged 205.06 model
calls, beam64 averaged 216.37, and beam128 averaged 217.86. This fresh validation
batch does not support implementing adaptive beam32->64->128 fallback yet; keep
the fixed pruned beam32 champion policy and gather a larger/harder non-test set
if more search-policy evidence is needed.

Larger fresh hard-puzzle follow-up: generated
`data/raw/wordoku-hard-fresh-5000-20260617.jsonl` from the Wordoku app exporter,
filtered to 5000 hard puzzles, and split it into 4000 train / 500 validation /
500 test records. On the 500-puzzle validation split, fixed pruned beam32 solved
495/500 at 190.174 average model calls, fixed pruned beam64 solved 498/500 at
204.41 average calls, and fixed pruned beam128 solved 500/500 at 213.372 average
calls. The implemented adaptive sweep config
`adaptive:32:8000,64:16000,128:32000` solved 500/500 at 206.144 average calls,
using beam64 fallback on 5 records and beam128 fallback on 2 records. This
supported adaptive fallback as a candidate solver policy for fresh hard generated
data. The formal production held-out adaptive run then solved 1500/1500 at
111.139 average model calls, so it is now the recorded production champion policy.
