# Wordoku AI

**Teaching a small neural network to solve Wordoku (9×9 word-Sudoku) — and showing that the search wrapped around the model matters more than the model itself.**

A next-cell predictor that is only **~60% accurate per cell** becomes a **99.5% full-puzzle solver** (1,493 / 1,500 held-out puzzles) once it guides a constraint-pruned beam search.

| Held-out solve rate | Per-cell accuracy | Architectures compared | Tests |
|---|---|---|---|
| **99.5%** | ~60% (search closes the gap) | MLP · CNN · GNN · Transformer | 121 |

![Search closes the gap a weak per-cell model leaves open](experiments/figures/accuracy_vs_solve.png)

📄 **[Read the full results writeup → RESULTS.md](RESULTS.md)** — methodology, ablations, the four-way architecture bake-off, RL fine-tuning, and an honest failure analysis. Every figure is regenerated from recorded run logs; no numbers are typed by hand.

### Highlights

- **Neuro-symbolic solver** — a neural per-cell policy guides beam search with MRV (most-constrained-cell) selection and immediate contradiction pruning. The symbolic structure does the heavy lifting: switching the cell-selection heuristic alone swings solve rate from **0.7% to 98.7%**, and pruning makes search both more accurate *and* ~3× cheaper.
- **Controlled ablations** — pruning, cell-selection heuristic, score mode, temperature, and beam width, each isolated on a validation split. Splits are by `puzzle_id`, so no cell from a test puzzle is ever seen in training.
- **Four-way architecture bake-off** — MLP / board-CNN / constraint-GNN / a constraint-biased Transformer, trained and evaluated on identical footing. The Transformer is the strongest per-cell predictor (52.3%).
- **Failure-mining loop + champion discipline** — solve misses are recycled into supervised training; a new challenger is promoted only if it beats the recorded champion on validation first.
- **RL fine-tuning** — REINFORCE on the downstream solve reward, reported honestly (modest sampled-reward gain; the wins still come from search).
- **Reproducible & tested** — the champion records its git commit, dataset, config, and exact command; 121 tests; every figure regenerates from run logs.

```bash
.venv/bin/python -m pip install -e '.[dev,torch,viz]'
.venv/bin/python -m wordoku_ai.figures   # regenerate all 11 figures from the run logs
```

---

`wordoku-ai` is a separate ML/research workspace for experiments on puzzles exported from the production Wordoku iOS app. It stays separate from the app repo — the app owns puzzle generation, gameplay, deterministic solving, and production code; this project consumes exported datasets without copying app source code or adding ML code to the app.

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
.venv/bin/python -m wordoku_ai.train_torch data/processed/wordoku-production-15000-20260614_splits_failure_augmented --model-path experiments/torch_mlp_h256_e20_rank_production_20260614_model.pt --run-log-path experiments/runs/torch_mlp_h256_e20_rank_production_20260614.json --epochs 20 --batch-size 256 --hidden-size 256 --learning-rate 0.001 --ranking-weight 0.2 --ranking-margin 0.0 --checkpoint-metric val_mrr --device cpu --seed 0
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

## Local Lab UI

Start the lightweight local web console from the repository root:

```bash
.venv/bin/python -m wordoku_ai.lab
# or, after installing the project:
wordoku-lab --host 127.0.0.1 --port 8765
```

The server prints the local URL and a startup token on startup. Protected API
requests send `X-Wordoku-Lab-Token`; POST requests also require
`Content-Type: application/json`. The page served at `/` embeds the token
automatically for the built-in frontend. It
serves a single dependency-free
HTML/CSS/JS page and JSON endpoints from Python's standard library. Arena is
the default tab; Models, Experiments, and Sweeps & jobs are secondary tabs. The
MVP can:

- discover training run JSON files under `experiments/runs`, champion JSON files
  under `experiments`, and existing `.pt` checkpoints under `experiments`;
- list recent `solve_strategy_sweep` results and show the best row per sweep;
- launch a head-to-head comparison for two selected models on the same raw JSONL
  records, optional split selector, beam width, max nodes, temperature, and
  record limit;
- use Arena Mode to load or randomize one puzzle from a raw JSONL file, run two
  selected models synchronously on that same puzzle, and replay their decisions
  side by side with board stepping, autoplay, changed-cell highlighting, and
  candidate rankings;
- default Arena selectors to the current champion and the most complementary
  challenger from local sweep reports, with puzzle filters for disagreements,
  champion-miss wins, and puzzles unsolved by all tracked models;
- show compact validation-only difference summaries so near-duplicate models do
  not compete visually with the more informative challengers;
- launch one h256 `wordoku_ai.train_torch` job with epochs, batch size, learning
  rate, ranking weight, checkpoint metric, output prefix, and device controls;
- poll in-memory job status while the page is open.

Use validation sweep/report output only for reporting and model comparison.
Leakage-safe targeted failure mining should use train-only or generated-dataset
outcome reports plus train-split example IDs, then mine failure states and train
the next challenger separately. Avoid rerunning held-out test comparisons unless
validation clearly improves first.

The first train-only targeted-failure pass is complete. Train beam32 reports for
the champion, rank 0.20, and rank 0.05 models selected 357 train-only target
puzzles, mined 1094 additional failure-state examples, and wrote
`data/processed/wordoku-production-15000-20260614_splits_targeted_failures_train`.
The resulting h256 challenger solved 1469/1500 validation puzzles at beam32,
below the current champion's 1481/1500, so it was not promoted and no held-out
test rerun was performed.

Arena `.pt` model traces load PyTorch checkpoints at request time, so they need
the optional torch environment installed. JSON tiny-softmax models remain
dependency-free.

By default, lab-launched outputs are written under `experiments/runs/lab/<job-id>/`.
Set `--project-root` when launching from elsewhere; paths are resolved against
that root and subprocesses run with that cwd. The server intentionally runs
local-only on `127.0.0.1` unless you pass a different `--host`. It does not run
jobs during tests, and it does not introduce an npm or hosted frontend stack.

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
9. Mine weak train-only or generated failure states with
   `wordoku_ai.targeted_failures` or `wordoku_ai.mine_failures --min-true-rank`.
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

That run is now complete:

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
- Search-pruning follow-up on the same checkpoint:
  `experiments/runs/wordoku-production-15000-20260614_h256_val_search_prune_sweep_temp10.json`
  solved 1500/1500 validation puzzles with beam32, temperature 1.0, and
  `--prune-contradictions`; the selected held-out run
  `experiments/runs/wordoku-production-15000-20260614_h256_test_prune_final_beam32_temp10.json`
  solved 1493/1500 test puzzles with 7 remaining hard `contradiction_pruned`
  failures. The recorded artifact is `experiments/champion_20260616.json`.
- Post-pruning challenger checks on validation did not justify a cascade:
  rank020, rank005, and the targeted-failure challenger each solved 1499/1500
  at pruned beam32, while the fixed champion solved 1500/1500. Diagnostic-only
  reruns on the 7 remaining held-out failures showed wider pruned beam search
  can recover them (`beam64` solved 5/7; `beam128` solved 7/7), but that result
  is not used as a new selected policy without fresh validation/train evidence.
- Fresh hard-puzzle validation check:
  `data/raw/wordoku-hard-fresh-5000-20260617.jsonl` contains 5000 new hard
  puzzles generated from the Wordoku app exporter and split into 4000/500/500
  train/validation/test records. On its 500-puzzle validation split, the current
  champion with pruned beam32 solved 495/500 at 190.174 avg model calls,
  fixed pruned beam64 solved 498/500 at 204.41 avg calls, and fixed pruned
  beam128 solved 500/500 at 213.372 avg calls. The implemented adaptive fallback
  policy `beam32 -> beam64 -> beam128` solved 500/500 at 206.144 avg calls,
  using beam64 fallback on 5 records and beam128 fallback on 2 records. Its
  aggregate output is
  `experiments/runs/wordoku-hard-fresh-5000-20260617_h256_val_prune_adaptive.json`.
- Formal adaptive production follow-up:
  `experiments/runs/wordoku-production-15000-20260614_h256_test_adaptive_final_temp10.json`
  evaluated the same checkpoint with adaptive pruned beam32->64->128 on the
  production held-out test split. It solved 1500/1500 puzzles, using beam64
  fallback on 7 records and beam128 fallback on 2 records, at 111.139 average
  model calls. The promoted solver artifact is `experiments/champion_20260617.json`.

Use the adaptive sweep policy with:

```bash
python3 -m wordoku_ai.solve_sweep ... --config adaptive:32:8000,64:16000,128:32000
```

Each attempt is tried sequentially per record and stops early when solved.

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
- Fresh generated hard-only export exists at
  `data/raw/wordoku-hard-fresh-20260617.jsonl`; its processed split lives under
  `data/processed/wordoku-hard-fresh-20260617_splits/`.
- Larger fresh generated hard-only export exists at
  `data/raw/wordoku-hard-fresh-5000-20260617.jsonl`; its processed split lives
  under `data/processed/wordoku-hard-fresh-5000-20260617_splits/`.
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
- Beam solve evaluation supports optional immediate contradiction pruning,
  cell-selection ablations, and score-mode ablations for search diagnostics.
- Failure-state mining can turn train-only/generated solve misses into extra
  supervised examples for controlled retraining experiments; validation misses
  are for reporting/comparison unless explicitly quarantined from model training.
- Rank-aware mining records true-rank and margin metadata for search-aware
  retraining experiments.
- Solve sweeps support temperature scaling for beam-search calibration, plus
  adaptive beam fallback configs such as
  `adaptive:32:8000,64:16000,128:32000`.
- The current best reproducible solver config is recorded in
  `experiments/champion_20260617.json`. It uses the same production-15000 h256
  failure-augmented MLP as `experiments/champion_20260616.json`, but promotes the
  adaptive pruned beam32->64->128 fallback policy; it solves 1500/1500 held-out
  production test puzzles.
- The adaptive policy evidence is recorded in
  `experiments/solver_policy_adaptive_20260617.json`. It first solved 500/500 on
  the larger fresh hard validation split at 206.144 average model calls, then was
  formally evaluated and promoted on the production held-out split.
- A diagnostic selector file for the 7 remaining pruned held-out failures is at
  `data/processed/wordoku-production-15000-20260614_pruned_test_failures_ids.jsonl`.
  Treat it as an analysis aid only, not a training or model-selection source.
- `wordoku_ai.champion` still records the historical 2026-06-13 champion in
  `experiments/champion_20260613.json` by default.
- `wordoku_ai.report` generates a static experiment dashboard at
  `experiments/reports/index.html`, and `wordoku_ai.train_torch` can refresh a
  live HTML report after each epoch.
- `wordoku_ai.simulator` generates a static side-by-side model replay dashboard
  at `experiments/simulator/index.html`.
- The generated 2026-06-13 run is summarized in
  `experiments/generated_20260613_summary.md`.
- A concise project summary is available at `experiments/project_summary.md`.
- The fresh 15000-record production dataset and run summary is in
  `experiments/production_20260614_dataset_summary.md`.
- The completed production-15000 h256 failure-augmented run is summarized in
  `experiments/production_20260614_dataset_summary.md` and
  `experiments/project_summary.md`.
- The MLP trainer now also supports optional search-aware ranking-loss training
  via `--ranking-weight`, `--ranking-margin`, and `--checkpoint-metric val_mrr`.
- Pytest coverage exists for data validation, baseline behavior, and
  preprocessing, splitting, and training.
- Large raw data, processed splits, and model checkpoints are intentionally not
  committed.
- No copied Wordoku app source code.
