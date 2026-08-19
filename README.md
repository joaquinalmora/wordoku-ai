# Wordoku AI

[![Tests](https://github.com/joaquinalmora/wordoku-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/joaquinalmora/wordoku-ai/actions/workflows/tests.yml)

**Teaching a small neural network to solve Wordoku (9×9 word-Sudoku) — and showing that the search wrapped around the model matters more than the model itself.**

A next-cell predictor that is only **~60% accurate per cell** becomes a **100% full-puzzle solver** (1,500 / 1,500 held-out puzzles) once it guides a constraint-pruned beam search — a fixed beam-32 champion solves 99.5%, and an adaptive beam policy recovers the last 7 hard puzzles for 100%.

| Held-out solve rate | Per-cell accuracy | Architectures compared | Tests |
|---|---|---|---|
| **100%** (99.5% fixed beam → 100% adaptive) | ~60% (search closes the gap) | MLP · CNN · GNN · Transformer | 121 |

![Search closes the gap that a weak per-cell model leaves open](experiments/figures/accuracy_vs_solve.png)

📄 **[Read the full results writeup → RESULTS.md](RESULTS.md)** — methodology, ablations, the four-way architecture bake-off, RL fine-tuning, and an honest failure analysis. Every figure is regenerated from recorded run logs; no numbers are typed by hand.

### Highlights

- **Neuro-symbolic solver** — a neural per-cell policy guides beam search with MRV (most-constrained-cell) selection and immediate contradiction pruning. The symbolic structure does the heavy lifting: switching the cell-selection heuristic alone swings solve rate from **0.7% to 98.7%**, and pruning makes search both more accurate *and* ~3× cheaper.
- **Controlled ablations** — pruning, cell-selection heuristic, score mode, temperature, and beam width, each isolated on a validation split. Splits are by `puzzle_id`, so no cell from a test puzzle is ever seen in training.
- **Four-way architecture bake-off** — MLP / board-CNN / constraint-GNN / a constraint-biased Transformer, trained and evaluated on identical footing. The Transformer is the strongest per-cell predictor (52.3%).
- **Failure-mining loop + champion discipline** — solve misses are recycled into supervised training; a new challenger is promoted only if it beats the recorded champion on validation first.
- **RL fine-tuning** — REINFORCE on the downstream solve reward, reported honestly (modest sampled-reward gain; the wins still come from search).
- **Reproducible & tested** — the champion records its git commit, dataset, config, and exact command; 121 tests; every figure regenerates from run logs.

---

`wordoku-ai` is a separate ML/research workspace for experiments on puzzles exported from the production [Wordoku iOS app](https://apps.apple.com/ca/app/wordoku/id6762939318). It stays separate from the app repo — the app owns puzzle generation, gameplay, deterministic solving, and production code; this project consumes exported datasets without copying app source code or adding ML code to the app.

## Getting started

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,torch,viz]'
.venv/bin/python -m pytest                 # 121 tests
.venv/bin/python -m wordoku_ai.figures     # regenerate all 9 figures from run logs
```

The deterministic Wordoku solver from the production app remains the 100%
correctness baseline; ML experiments are compared against that standard, not
treated as a replacement for it.

## Repository layout

```text
wordoku-ai/
  data/
    raw/          # JSON/JSONL exports from the app; gitignored except placeholders.
    processed/    # Derived datasets; gitignored except placeholders.
  experiments/    # Run logs, champions, figures; no large checkpoints.
  notebooks/      # Exploratory notebooks; kept small.
  src/wordoku_ai/ # Dataset loading, training, solver, and figure code.
```

## More

- **[RESULTS.md](RESULTS.md)** — the full results writeup: methodology, ablations,
  architecture bake-off, RL fine-tuning, and failure analysis.
- **[DEV_LOG.md](DEV_LOG.md)** — operational log: data flow, reproduction commands,
  the local Lab UI, the experiment milestone log, and current status.
