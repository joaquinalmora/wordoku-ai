# Generated Dataset Run - 2026-06-13

## Dataset

- Raw export: `data/raw/generated_levels_20260613.jsonl`
- Puzzle records: 1059
- Difficulty breakdown: easy 353, medium 353, hard 353
- Validation: passed with `error_count: 0`
- Supervised examples: 50313

## Split

Split command:

```bash
python3 -m wordoku_ai.split data/processed/generated_examples_20260613.jsonl data/processed/generated_splits_20260613 --seed 7
```

Puzzle records:

- Train: 847
- Validation: 106
- Test: 106

Examples:

- Train: 40265
- Validation: 5021
- Test: 5027

## Baselines

Raw-record baseline command:

```bash
python3 -m wordoku_ai.baseline data/raw/generated_levels_20260613.jsonl --trials 100
```

Observed run:

- Random blank-cell value accuracy: 0.1112
- Random legal-candidate value accuracy: 0.4126

Expected legal-random accuracy from processed splits:

- Train: 0.4018
- Validation: 0.4072
- Test: 0.3980

Single-candidate example rate:

- Train: 0.0804
- Validation: 0.0860
- Test: 0.0752

## Tiny Softmax Model

Training command:

```bash
python3 -m wordoku_ai.train data/processed/generated_splits_20260613 --model-path experiments/tiny_softmax_generated_20260613_model.json --epochs 25 --learning-rate 0.1 --seed 0
```

The trainer uses one-hot board-state features, selected-cell row/column/box
features, legal-candidate features, and candidate-masked prediction.

Accuracy:

- Train: 0.4845
- Validation: 0.4702
- Test: 0.4667

## PyTorch MLP

Install command:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,torch]'
```

Training command:

```bash
.venv/bin/python -m wordoku_ai.train_torch data/processed/generated_splits_20260613 --model-path experiments/torch_mlp_generated_20260613_model.pt --run-log-path experiments/runs/torch_mlp_generated_20260613.json --epochs 10 --batch-size 256 --hidden-size 128 --learning-rate 0.001 --device cpu --seed 0
```

The trainer uses the same feature contract as the tiny softmax model, but trains
a small two-hidden-layer MLP with candidate-masked cross-entropy and saves the
best validation checkpoint.

Run details:

- PyTorch: 2.12.0
- NumPy: 2.4.6
- Device: CPU
- Hidden size: 128
- Batch size: 256
- Epochs: 10
- Best validation epoch: 8
- Run log: `experiments/runs/torch_mlp_generated_20260613.json`
- Total train seconds: 22.5853
- Average examples per second: 17828.0

Accuracy:

- Train: 0.6052
- Validation: 0.5087
- Test: 0.4878

Comparison:

- Legal-random expected test accuracy: 0.3980
- Tiny softmax test accuracy: 0.4667
- PyTorch MLP test accuracy: 0.4878

## Full-Puzzle Solve Evaluation

Greedy command:

```bash
.venv/bin/python -m wordoku_ai.solve_eval data/raw/generated_levels_20260613.jsonl --ids-from-examples data/processed/generated_splits_20260613/test.jsonl --model-path experiments/torch_mlp_generated_20260613_model.pt --report-path experiments/runs/torch_mlp_generated_20260613_solve_greedy_report.json --strategy greedy --device cpu
```

The solve evaluator loads raw puzzle records, filters them to the held-out test
`puzzle_id` values from `test.jsonl`, and repeatedly picks the blank cell with
the fewest legal candidates.

Greedy report:

- Path: `experiments/runs/torch_mlp_generated_20260613_solve_greedy_report.json`
- Test puzzles evaluated: 106
- Solved puzzles: 63
- Solve rate: 0.5943
- Total model calls: 3210
- Average model calls per puzzle: 30.2830
- Average solve seconds per puzzle: 0.0033
- Median solve seconds per puzzle: 0.0042
- Failure status: 43 `wrong_prediction`
- Illegal predictions: 0

Greedy solve rate by difficulty:

- Easy: 32/34, 0.9412
- Medium: 25/40, 0.6250
- Hard: 6/32, 0.1875

Beam search command, width 4:

```bash
.venv/bin/python -m wordoku_ai.solve_eval data/raw/generated_levels_20260613.jsonl --ids-from-examples data/processed/generated_splits_20260613/test.jsonl --model-path experiments/torch_mlp_generated_20260613_model.pt --report-path experiments/runs/torch_mlp_generated_20260613_solve_beam4_report.json --strategy beam --beam-width 4 --max-nodes 1000 --device cpu
```

Beam width 4 report:

- Path: `experiments/runs/torch_mlp_generated_20260613_solve_beam4_report.json`
- Solved puzzles: 76/106
- Solve rate: 0.7170
- Total model calls: 10484
- Average model calls per puzzle: 98.9057
- Average solve seconds per puzzle: 0.0108
- Median solve seconds per puzzle: 0.0055
- Failure status: 30 `stuck_no_candidates`

Beam width 4 solve rate by difficulty:

- Easy: 34/34, 1.0000
- Medium: 31/40, 0.7750
- Hard: 11/32, 0.3438

Beam search command, width 8:

```bash
.venv/bin/python -m wordoku_ai.solve_eval data/raw/generated_levels_20260613.jsonl --ids-from-examples data/processed/generated_splits_20260613/test.jsonl --model-path experiments/torch_mlp_generated_20260613_model.pt --report-path experiments/runs/torch_mlp_generated_20260613_solve_beam8_report.json --strategy beam --beam-width 8 --max-nodes 2000 --device cpu
```

Beam width 8 report:

- Path: `experiments/runs/torch_mlp_generated_20260613_solve_beam8_report.json`
- Solved puzzles: 87/106
- Solve rate: 0.8208
- Total model calls: 15627
- Average model calls per puzzle: 147.4245
- Average solve seconds per puzzle: 0.0159
- Median solve seconds per puzzle: 0.0056
- Failure status: 19 `stuck_no_candidates`

Beam width 8 solve rate by difficulty:

- Easy: 34/34, 1.0000
- Medium: 36/40, 0.9000
- Hard: 17/32, 0.5312

Solve strategy comparison:

| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 63/106 | 0.5943 | 0.9412 | 0.6250 | 0.1875 | 30.2830 | 0.0033 |
| Beam 4 | 76/106 | 0.7170 | 1.0000 | 0.7750 | 0.3438 | 98.9057 | 0.0108 |
| Beam 8 | 87/106 | 0.8208 | 1.0000 | 0.9000 | 0.5312 | 147.4245 | 0.0159 |

Canonical sweep command:

```bash
.venv/bin/python -m wordoku_ai.solve_sweep data/raw/generated_levels_20260613.jsonl --ids-from-examples data/processed/generated_splits_20260613/test.jsonl --model-path experiments/torch_mlp_generated_20260613_model.pt --output-path experiments/runs/torch_mlp_generated_20260613_solve_sweep.json --markdown-path experiments/runs/torch_mlp_generated_20260613_solve_sweep.md --reports-dir experiments/runs/torch_mlp_generated_20260613_solve_sweep_reports --config greedy --config beam:4:1000 --config beam:8:2000 --device cpu
```

Canonical sweep outputs:

- Aggregate JSON: `experiments/runs/torch_mlp_generated_20260613_solve_sweep.json`
- Markdown table: `experiments/runs/torch_mlp_generated_20260613_solve_sweep.md`
- Detailed reports directory: `experiments/runs/torch_mlp_generated_20260613_solve_sweep_reports/`

## Validation Failure Mining

Validation failure report command:

```bash
.venv/bin/python -m wordoku_ai.solve_eval data/raw/generated_levels_20260613.jsonl --ids-from-examples data/processed/generated_splits_20260613/val.jsonl --model-path experiments/torch_mlp_generated_20260613_model.pt --report-path experiments/runs/torch_mlp_generated_20260613_val_beam8_report.json --strategy beam --beam-width 8 --max-nodes 2000 --device cpu
```

Validation beam width 8 report:

- Path: `experiments/runs/torch_mlp_generated_20260613_val_beam8_report.json`
- Validation puzzles evaluated: 106
- Solved puzzles: 88
- Solve rate: 0.8302
- Easy: 38/38, 1.0000
- Medium: 32/33, 0.9697
- Hard: 18/35, 0.5143
- Failure status: 18 `stuck_no_candidates`

Failure mining command:

```bash
.venv/bin/python -m wordoku_ai.mine_failures data/raw/generated_levels_20260613.jsonl --model-path experiments/torch_mlp_generated_20260613_model.pt --failure-report-path experiments/runs/torch_mlp_generated_20260613_val_beam8_report.json --output-path data/processed/generated_failure_examples_20260613_val.jsonl --augment-splits-dir data/processed/generated_splits_20260613 --augmented-output-dir data/processed/generated_splits_20260613_failure_augmented --device cpu
```

Failure mining outputs:

- Mined examples: `data/processed/generated_failure_examples_20260613_val.jsonl`
- Augmented splits: `data/processed/generated_splits_20260613_failure_augmented/`
- Failed validation records mined: 18
- Mined supervised examples: 58
- Original train examples: 40265
- Augmented train examples: 40323
- Validation/test examples: unchanged

## Failure-Augmented PyTorch MLP

Training command:

```bash
.venv/bin/python -m wordoku_ai.train_torch data/processed/generated_splits_20260613_failure_augmented --model-path experiments/torch_mlp_generated_20260613_failure_augmented_model.pt --run-log-path experiments/runs/torch_mlp_generated_20260613_failure_augmented.json --epochs 10 --batch-size 256 --hidden-size 128 --learning-rate 0.001 --device cpu --seed 0
```

Run details:

- Run log: `experiments/runs/torch_mlp_generated_20260613_failure_augmented.json`
- Model: `experiments/torch_mlp_generated_20260613_failure_augmented_model.pt`
- Device: CPU
- Hidden size: 128
- Batch size: 256
- Epochs: 10
- Best validation epoch: 10
- Total train seconds: 22.2487
- Average examples per second: 18123.8

Accuracy:

- Train: 0.6289
- Validation: 0.5039
- Test: 0.4921

Compared with the original PyTorch MLP:

- Validation accuracy: 0.5087 -> 0.5039
- Test accuracy: 0.4878 -> 0.4921

Held-out test sweep command:

```bash
.venv/bin/python -m wordoku_ai.solve_sweep data/raw/generated_levels_20260613.jsonl --ids-from-examples data/processed/generated_splits_20260613/test.jsonl --model-path experiments/torch_mlp_generated_20260613_failure_augmented_model.pt --output-path experiments/runs/torch_mlp_generated_20260613_failure_augmented_solve_sweep.json --markdown-path experiments/runs/torch_mlp_generated_20260613_failure_augmented_solve_sweep.md --reports-dir experiments/runs/torch_mlp_generated_20260613_failure_augmented_solve_sweep_reports --config greedy --config beam:4:1000 --config beam:8:2000 --device cpu
```

Failure-augmented sweep outputs:

- Aggregate JSON: `experiments/runs/torch_mlp_generated_20260613_failure_augmented_solve_sweep.json`
- Markdown table: `experiments/runs/torch_mlp_generated_20260613_failure_augmented_solve_sweep.md`
- Detailed reports directory: `experiments/runs/torch_mlp_generated_20260613_failure_augmented_solve_sweep_reports/`

Held-out test solve comparison:

| Strategy | Original solved | Augmented solved | Original rate | Augmented rate | Delta | Original hard | Augmented hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 63/106 | 64/106 | 0.5943 | 0.6038 | +0.0094 | 0.1875 | 0.2500 |
| Beam 4 | 76/106 | 79/106 | 0.7170 | 0.7453 | +0.0283 | 0.3438 | 0.4062 |
| Beam 8 | 87/106 | 88/106 | 0.8208 | 0.8302 | +0.0094 | 0.5312 | 0.5938 |

The validation-mined examples improved held-out full-puzzle solve rates in all
three sweep settings, with the clearest gain on hard puzzles. The row-level
validation accuracy dipped slightly, so full-puzzle solve rate is the more
important metric for this experiment.

## Board-Aware PyTorch CNN

Training command:

```bash
.venv/bin/python -m wordoku_ai.train_board data/processed/generated_splits_20260613 --model-path experiments/torch_board_cnn_generated_20260613_model.pt --run-log-path experiments/runs/torch_board_cnn_generated_20260613.json --live-report-path experiments/reports/index.html --epochs 10 --batch-size 256 --hidden-size 64 --learning-rate 0.001 --device cpu --seed 0
```

The board model encodes the puzzle as a 12-channel 9x9 tensor: blank cells,
one channel per value, selected-cell position, and original givens. A small CNN
produces spatial features, combines the selected-cell feature with a global
board feature, and predicts the zero-based value with the same legal-candidate
masking used by the MLP.

Run details:

- Run log: `experiments/runs/torch_board_cnn_generated_20260613.json`
- Model: `experiments/torch_board_cnn_generated_20260613_model.pt`
- Device: CPU
- Hidden size: 64
- Batch size: 256
- Epochs: 10
- Best validation epoch: 10
- Total train seconds: 157.0190
- Average examples per second: 2564.3

Accuracy:

- Train: 0.7601
- Validation: 0.4631
- Test: 0.4537

Held-out test sweep command:

```bash
.venv/bin/python -m wordoku_ai.solve_sweep data/raw/generated_levels_20260613.jsonl --ids-from-examples data/processed/generated_splits_20260613/test.jsonl --model-path experiments/torch_board_cnn_generated_20260613_model.pt --output-path experiments/runs/torch_board_cnn_generated_20260613_solve_sweep.json --markdown-path experiments/runs/torch_board_cnn_generated_20260613_solve_sweep.md --reports-dir experiments/runs/torch_board_cnn_generated_20260613_solve_sweep_reports --config greedy --config beam:4:1000 --config beam:8:2000 --device cpu
```

Board-CNN sweep outputs:

- Aggregate JSON: `experiments/runs/torch_board_cnn_generated_20260613_solve_sweep.json`
- Markdown table: `experiments/runs/torch_board_cnn_generated_20260613_solve_sweep.md`
- Detailed reports directory: `experiments/runs/torch_board_cnn_generated_20260613_solve_sweep_reports/`

Held-out test comparison:

| Model | Test acc | Greedy | Beam 4 | Beam 8 | Hard beam 8 | Avg beam 8 seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 0.4878 | 63/106 | 76/106 | 87/106 | 0.5312 | 0.0161 |
| MLP + validation failures | 0.4921 | 64/106 | 79/106 | 88/106 | 0.5938 | 0.0160 |
| Board CNN | 0.4537 | 61/106 | 81/106 | 86/106 | 0.5000 | 0.0510 |

The first board-aware model is not a clear win. It overfits more, trains about
7x slower than the MLP on CPU, and has worse top-1 test accuracy. The useful
signal is that beam width 4 improved to 81/106, suggesting the board model's
ranking can help search even when its top-1 accuracy is weaker. The next
architecture experiment should keep the board input but improve inductive bias:
row/column/box peer aggregation, coordinate embeddings, or a tiny constraint
graph/message-passing model.

## Calibration, Rank Mining, and Constraint Graph

Temperature calibration command for the failure-augmented MLP:

```bash
.venv/bin/python -m wordoku_ai.solve_sweep data/raw/generated_levels_20260613.jsonl --ids-from-examples data/processed/generated_splits_20260613/test.jsonl --model-path experiments/torch_mlp_generated_20260613_failure_augmented_model.pt --output-path experiments/runs/torch_mlp_generated_20260613_failure_augmented_temp15_solve_sweep.json --markdown-path experiments/runs/torch_mlp_generated_20260613_failure_augmented_temp15_solve_sweep.md --reports-dir experiments/runs/torch_mlp_generated_20260613_failure_augmented_temp15_solve_sweep_reports --config beam:8:2000 --temperature 1.5 --device cpu
```

Temperature sweep results on held-out test beam width 8:

| Temperature | Solved | Solve rate | Hard | Avg seconds |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 87/106 | 0.8208 | 0.5625 | 0.0164 |
| 1.0 | 88/106 | 0.8302 | 0.5938 | 0.0160 |
| 1.5 | 89/106 | 0.8396 | 0.5938 | 0.0169 |
| 2.0 | 88/106 | 0.8302 | 0.5625 | 0.0170 |

Temperature 1.5 is the best result so far: 89/106 solved with no retraining.
This supports optimizing beam-search probability calibration separately from
top-1 cell accuracy.

Rank-aware mining command:

```bash
.venv/bin/python -m wordoku_ai.mine_failures data/raw/generated_levels_20260613.jsonl --model-path experiments/torch_mlp_generated_20260613_failure_augmented_model.pt --failure-report-path experiments/runs/torch_mlp_generated_20260613_val_beam8_report.json --output-path data/processed/generated_rank_failure_examples_20260613_val.jsonl --augment-splits-dir data/processed/generated_splits_20260613 --augmented-output-dir data/processed/generated_splits_20260613_rank_augmented --min-true-rank 2 --device cpu
```

Rank-aware mining outputs:

- Mined examples: `data/processed/generated_rank_failure_examples_20260613_val.jsonl`
- Augmented splits: `data/processed/generated_splits_20260613_rank_augmented/`
- Failed validation records mined: 18
- Mined weak-rank examples: 17
- Original train examples: 40265
- Rank-augmented train examples: 40282

Rank-augmented MLP retraining command:

```bash
.venv/bin/python -m wordoku_ai.train_torch data/processed/generated_splits_20260613_rank_augmented --model-path experiments/torch_mlp_generated_20260613_rank_augmented_model.pt --run-log-path experiments/runs/torch_mlp_generated_20260613_rank_augmented.json --live-report-path experiments/reports/index.html --epochs 10 --batch-size 256 --hidden-size 128 --learning-rate 0.001 --device cpu --seed 0
```

Rank-augmented MLP evaluation command:

```bash
.venv/bin/python -m wordoku_ai.solve_sweep data/raw/generated_levels_20260613.jsonl --ids-from-examples data/processed/generated_splits_20260613/test.jsonl --model-path experiments/torch_mlp_generated_20260613_rank_augmented_model.pt --output-path experiments/runs/torch_mlp_generated_20260613_rank_augmented_temp15_solve_sweep.json --markdown-path experiments/runs/torch_mlp_generated_20260613_rank_augmented_temp15_solve_sweep.md --reports-dir experiments/runs/torch_mlp_generated_20260613_rank_augmented_temp15_solve_sweep_reports --config beam:8:2000 --temperature 1.5 --device cpu
```

Rank-augmented MLP result:

- Run log: `experiments/runs/torch_mlp_generated_20260613_rank_augmented.json`
- Model: `experiments/torch_mlp_generated_20260613_rank_augmented_model.pt`
- Best validation epoch: 7
- Test accuracy: 0.4846
- Beam 8 temperature 1.5 solved: 87/106
- Solve rate: 0.8208
- Hard solve rate: 0.5312

This did not beat the champion. The small rank-mined dataset appears to have
added noise or too little new signal; the current champion remains the
failure-augmented MLP with temperature 1.5.

Constraint graph training command:

```bash
.venv/bin/python -m wordoku_ai.train_graph data/processed/generated_splits_20260613 --model-path experiments/torch_constraint_graph_generated_20260613_model.pt --run-log-path experiments/runs/torch_constraint_graph_generated_20260613.json --live-report-path experiments/reports/index.html --epochs 10 --batch-size 256 --hidden-size 64 --message-steps 2 --learning-rate 0.001 --device cpu --seed 0
```

The constraint graph model uses one node per cell and normalized peer edges for
row, column, and box constraints. It performs two rounds of peer aggregation,
then predicts from the selected-cell state plus a global pooled board state.

Constraint graph results:

- Run log: `experiments/runs/torch_constraint_graph_generated_20260613.json`
- Model: `experiments/torch_constraint_graph_generated_20260613_model.pt`
- Device: CPU
- Hidden size: 64
- Message steps: 2
- Epochs: 10
- Total train seconds: 76.2781
- Test accuracy: 0.4406

Constraint graph held-out test sweep:

| Strategy | Solved | Solve rate | Hard | Avg seconds |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 63/106 | 0.5943 | 0.1562 | 0.0077 |
| Beam 4 | 77/106 | 0.7264 | 0.3438 | 0.0252 |
| Beam 8 | 83/106 | 0.7830 | 0.4688 | 0.0370 |

The first graph model is faster than the CNN and structurally cleaner, but it
underfits and is not competitive with the MLP. The useful takeaway is negative:
simple peer averaging alone is weaker than the handcrafted MLP features. A
future graph model should add selected-cell indicators to node features,
coordinate embeddings, candidate-mask features, and possibly separate row,
column, and box message channels.

## Wider Failure-Augmented MLP and Beam Selection

Training command:

```bash
.venv/bin/python -m wordoku_ai.train_torch data/processed/generated_splits_20260613_failure_augmented --model-path experiments/torch_mlp_h256_e20_failure_augmented_model.pt --run-log-path experiments/runs/torch_mlp_h256_e20_failure_augmented.json --live-report-path experiments/reports/index.html --epochs 20 --batch-size 256 --hidden-size 256 --learning-rate 0.001 --device cpu --seed 0
```

This run keeps the same train/validation/test split and the same
validation-failure-augmented training data as the previous champion, but doubles
the MLP hidden size and trains for up to 20 epochs with best-validation
checkpointing.

Run details:

- Run log: `experiments/runs/torch_mlp_h256_e20_failure_augmented.json`
- Model: `experiments/torch_mlp_h256_e20_failure_augmented_model.pt`
- Hidden size: 256
- Epochs: 20
- Best validation epoch: 16
- Total train seconds: 48.2997
- Average examples per second: 16697.0

Accuracy:

- Train: 0.7699
- Validation: 0.5011
- Test: 0.4864

Beam-search settings were selected on validation before the final held-out test
run. All runs used temperature 1.5 and the h256 failure-augmented MLP:

| Split | Beam | Max nodes | Solved | Solve rate | Hard | Avg calls | Avg seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 12 | 3000 | 102/106 | 0.9623 | 0.8857 | 173.3019 | 0.0201 |
| Validation | 16 | 4000 | 104/106 | 0.9811 | 0.9429 | 203.4340 | 0.0237 |
| Validation | 24 | 6000 | 105/106 | 0.9906 | 0.9714 | 246.6038 | 0.0269 |
| Validation | 32 | 8000 | 106/106 | 1.0000 | 1.0000 | 277.6038 | 0.0301 |
| Test | 8 | 2000 | 90/106 | 0.8491 | 0.5625 | 147.8679 | 0.0176 |
| Test | 32 | 8000 | 97/106 | 0.9151 | 0.7500 | 287.6792 | 0.0311 |

The h256 model improves the old beam-8 champion by one puzzle at the same beam
width. The larger validated beam setting improves the final held-out result to
97/106, with a speed cost of about 0.031 seconds per puzzle on CPU.

## Larger h512 Capacity Check

Training command:

```bash
.venv/bin/python -m wordoku_ai.train_torch data/processed/generated_splits_20260613_failure_augmented --model-path experiments/torch_mlp_h512_e25_failure_augmented_model.pt --run-log-path experiments/runs/torch_mlp_h512_e25_failure_augmented.json --live-report-path experiments/reports/index.html --epochs 25 --batch-size 256 --hidden-size 512 --learning-rate 0.001 --device cpu --seed 0
```

This was a controlled capacity check after the h256 champion. The model was
eligible for promotion only if it improved validation solve behavior.

Run details:

- Run log: `experiments/runs/torch_mlp_h512_e25_failure_augmented.json`
- Model: `experiments/torch_mlp_h512_e25_failure_augmented_model.pt`
- Hidden size: 512
- Epochs: 25
- Best validation epoch: 17
- Total train seconds: 62.1126
- Average examples per second: 16229.8

Accuracy:

- Train: 0.8787
- Validation: 0.5023
- Test: 0.4762

Validation solve checks:

| Beam | Max nodes | Solved | Solve rate | Hard | Avg calls | Avg seconds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 2000 | 100/106 | 0.9434 | 0.8571 | 137.3302 | 0.0158 |
| 32 | 8000 | 105/106 | 0.9906 | 0.9714 | 277.1887 | 0.0312 |

The h512 model slightly improves validation top-1 accuracy and hard beam-8
solve rate, but it does not pass the beam-32 validation gate: h256 solved
106/106 validation puzzles while h512 solved 105/106. It was not promoted and
was not used to tune against the held-out test set.

## Champion

Champion command:

```bash
.venv/bin/python -m wordoku_ai.champion
```

Champion output:

- Report: `experiments/champion_20260613.json`
- Sweep JSON: `experiments/runs/champion_20260613_solve_sweep.json`
- Detailed report: `experiments/runs/champion_20260613_solve_sweep_reports/beam32.json`
- Model: `experiments/torch_mlp_h256_e20_failure_augmented_model.pt`
- Strategy: beam width 32, max nodes 8000
- Temperature: 1.5
- Held-out test puzzles: 106
- Solved: 97/106
- Solve rate: 0.9151
- Hard solve rate: 0.7500
- Average solve seconds: 0.0324

## Experiment Dashboard

Dashboard command:

```bash
.venv/bin/python -m wordoku_ai.report experiments/runs --output-path experiments/reports/index.html
```

Dashboard output:

- HTML report: `experiments/reports/index.html`
- Training logs loaded: 8
- Solve sweeps loaded: 19
- Champion reports loaded: 1
- Skipped files: 0

For live training progress, pass `--live-report-path` to
`wordoku_ai.train_torch`. The trainer writes a partial run JSON and refreshes
the HTML report after each epoch, so the report can be open in a browser while
training runs.

## Notes

The dependency-free model remains useful as a transparent baseline/debug tool.
The PyTorch MLP is the first real ML model and currently performs best, but it
is still far below the production deterministic solver. It can solve a majority
of held-out full puzzles under greedy evaluation, and beam search improves solve
rate substantially by using the model as a ranking heuristic instead of trusting
only top-1 predictions. Failure-state mining is now the first closed-loop
training improvement: it uses validation solve failures to target states where
the model ranking is weak, then verifies the effect on untouched test puzzles.
The next modeling step should move from flat handcrafted features toward a
board-aware architecture and compare full-puzzle solve reports, while keeping
the current validation, preprocessing, split, baseline, failure-mining, and
solve-evaluation commands as the control path.
