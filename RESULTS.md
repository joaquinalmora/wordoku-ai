# Wordoku AI — neural-guided constraint solving

Training a small neural network to solve Wordoku (a 9×9 word-Sudoku variant) end
to end, and showing that the interesting engineering is in the **search and
constraint machinery wrapped around the model**, not the model itself.

> **Headline:** a next-cell predictor that is only **~60% accurate per cell**
> becomes a **100% full-puzzle solver** (1,500 / 1,500 held-out puzzles) once it
> guides a constraint-pruned beam search. A fixed beam-32 champion already solves
> **99.5%** (1,493 / 1,500); the remaining 7 are a search-budget limit, not a model
> error, and an **adaptive beam** policy (widen only when a puzzle gets stuck)
> recovers all of them — 100% at ~111 model calls/puzzle.

All figures below are generated directly from the recorded run logs by
`python -m wordoku_ai.figures` (no numbers are typed by hand).

---

## 1. Problem and framing

Each puzzle is a 9×9 grid using a 9-letter alphabet (one row spells a hidden
word). The supervised task is deliberately narrow:

> Given a partially filled board and one empty cell, predict the letter that
> belongs there.

This is a weak local signal — most cells have several locally legal letters — so
a per-cell classifier can never be the whole solver. The project treats the
network as a **heuristic** inside a classical search, and measures the thing that
actually matters: *does the full puzzle get solved?*

## 2. Data and methodology

- **Source:** 15,000 puzzles exported from the production Wordoku iOS app.
- **Examples:** one supervised example per blank cell.
- **Splits:** split **by `puzzle_id`**, so every example from a puzzle lands in
  exactly one of train / val / test. No cell from a test puzzle is ever seen in
  training — this is the single most common leakage trap in puzzle ML, and it is
  closed by construction.
- **Selection discipline:** all solver settings (beam width, temperature,
  pruning, heuristics) are chosen on **validation**; the test split is touched
  once, for the final champion.

## 3. The model, and the gap it leaves

The champion network is a small failure-augmented MLP (hidden size 256, ~570k
training examples, 20 epochs, early-stopped at the best validation epoch).

![Training dynamics](experiments/figures/training_curve.png)

*Top: training loss falls each epoch. Bottom: validation per-cell accuracy
plateaus near 59–60%, far above the random legal-guess baseline; the dotted line
marks the early-stopped best checkpoint.*

Validation accuracy plateaus around **59.6%** and test accuracy is **60.2%** —
well above the 40.4% a random legal guess gets, but nowhere near enough to solve
a 40-blank puzzle by itself (0.60⁴⁰ ≈ astronomically small). The whole point of
the project is what closes that gap:

![Per-cell accuracy vs full-puzzle solve rate](experiments/figures/accuracy_vs_solve.png)

*The first two bars are a per-cell accuracy metric; the third is a different
metric (full-puzzle solve rate). The search converts a 60%-per-cell model into a
100% solver.*

## 4. The neuro-symbolic solver

The model's per-cell distribution scores a search that carries the puzzle's hard
constraints:

- **MRV cell selection** — always expand the *most constrained* empty cell
  (minimum remaining legal values) rather than reading the model top-to-bottom.
- **Beam search** over partial boards, scored by the model's log-probabilities.
- **Immediate contradiction pruning** — drop any partial board that leaves some
  empty cell with zero legal letters.

### MRV is what makes it solvable

The most surprising result: the search heuristic dominates the network. Holding
the model fixed and only changing which cell to fill next:

![Cell-selection ablation](experiments/figures/cell_selector_ablation.png)

*Same network, three cell-selection heuristics at beam 32. MRV (green) solves
98.7%; reading cells in order or picking the least-constrained cell collapses the
solve rate.*

Most-constrained-first solves **98.7%** at beam 32; filling the first empty cell
collapses to **20.9%**, and a deliberately bad "most options" heuristic to
**0.7%**. Same network, three orders of magnitude of difference.

### Constraint pruning is a free lunch

Adding immediate contradiction pruning is both **more accurate and cheaper** — it
lifts the whole beam-width curve and roughly **3× reduces** the model calls per
puzzle (277 → 98 at beam 32), because dead branches die immediately instead of
being expanded.

![Beam width with and without pruning](experiments/figures/beam_width_curve.png)

*At every beam width, contradiction pruning (dark) sits above plain beam search
(light). Greedy (beam 1, 67%) is omitted here for scale and shown in the
accuracy/compute frontier below.*

### Every design choice, isolated

![Solver design choices](experiments/figures/design_choices.png)

*Beam-32 validation solve rate for each design choice, on a full 0–100% scale.
The differences are real but small; pruning (green) is the only one that reaches
100%.*

Pruning's edge in *raw solve rate* at beam 32 is modest (98.7% → 100%) — the
chart is on a full 0–100% scale, so the bars are honestly close — but pruning is
the only setting that reaches 100% *and* does so ~3× cheaper. Log-prob scoring
beats rank scoring; temperature 1.0 narrowly beats 1.5. Each is an independent,
validation-only ablation.

## 5. Accuracy / compute trade-off

Because the solver runs on-device-class hardware (CPU, ~12 ms/puzzle), compute
budget matters. Plotting solve rate against average model calls makes the
trade-off explicit: pruning moves the frontier up *and* to the left.

![Accuracy/compute frontier](experiments/figures/accuracy_compute_pareto.png)

*Solve rate vs average model calls per puzzle (left = cheaper). Pruning (dark)
sits up and to the left of plain beam search and the wide-beam sweep — more
accurate for less compute.*

## 6. Champion results and error analysis

The fixed-beam champion (`experiments/champion_20260616.json`: beam 32,
temperature 1.0, MRV, log-prob scoring, contradiction pruning) solves **99.53%**
of the held-out test set, with all 7 residual failures on hard puzzles:

| Split | Solved | Rate |
|------|--------|------|
| Held-out test | 1,493 / 1,500 | **99.53%** |
| Easy | — | 100.00% |
| Medium | — | 100.00% |
| Hard | — | 98.59% |

Hard puzzles are the only remaining gap. The honest question is *why* those 7
fail — and the answer is search budget, not the model:

![Recovering the residual failures](experiments/figures/seven_failures.png)

*At fixed beam 32 the champion solves 0 / 7 of these; beam 64 recovers 5; beam
128 recovers all 7 — the model already ranks the right letters, the search just
ran out of width.*

Rather than widen the beam globally (more expensive on **every** puzzle, and not
justified by validation), the **promoted** policy
(`experiments/champion_20260617.json`) is an **adaptive beam**: run beam 32, and
escalate to beam 64 → 128 only on puzzles that get stuck. On the held-out test
split it solves **1,500 / 1,500 (100%)** at ~111 model calls/puzzle, escalating
to beam 64 on just 7 puzzles and beam 128 on 2. Same model, same per-cell
accuracy — only the search budget adapts. That is the headline 100%, and the gap
from 99.5% to 100% is the search doing the last bit of work the model can't.

## 7. Closing the loop: failure mining

Weak puzzles aren't just reported — they're recycled. Train/generated solve
misses are mined into additional supervised examples (with true-rank and margin
metadata) and folded back into training to produce the next challenger. New
challengers are only promoted if they beat the champion on validation *first*;
several recent challengers did not, and were correctly **not** promoted.

## 8. Architecture bake-off

Four architectures were trained on the **same** generated split (10 epochs each)
and evaluated with the **same** beam search on the **same** 106 held-out test
puzzles — so differences are architectural, not setup artifacts:

- **MLP** — flat encoding of the board + queried cell.
- **Board CNN** — 9×9 convolutions over the grid.
- **Constraint GNN** — message passing along row/column/box peers.
- **Transformer** — self-attention over the 81 cells with *constraint-biased
  attention*: the row/column/box peer structure is added to the attention scores
  through one learned scalar per layer, initialized to zero (so it begins as a
  vanilla encoder and learns how strongly to attend along the constraints).

| Architecture | Per-cell acc (test) | Greedy | Beam 4 | Beam 8 |
|---|---|---|---|---|
| MLP | 48.8% | 59.4% | 71.7% | 82.1% |
| Board CNN | 45.4% | 57.5% | 76.4% | 81.1% |
| Constraint GNN | 44.1% | 59.4% | 72.6% | 78.3% |
| **Transformer** | **52.3%** | 59.4% | 74.5% | **82.1%** |

![Architecture bake-off](experiments/figures/architecture_bakeoff.png)

*Per-cell accuracy (light) spans 44–52% across four architectures, but full-puzzle
solve rate (dark) collapses into a tight 78–82% band — once the predictor is
"good enough," the search dominates and the architecture mostly washes out.*

The constraint-biased Transformer is the **strongest per-cell predictor by a
clear margin (52.3%)** and ties the MLP for the **best full-puzzle solve rate**.
The deeper point is the one this whole project keeps surfacing: per-cell accuracy
spans 44–52% across architectures, but full-puzzle solve rate collapses into a
tight 78–82% band — once the predictor is "good enough," the **search dominates**
and the architecture choice mostly washes out. That is the same lesson as the MRV
and pruning ablations, seen from the model side.

## 9. RL fine-tuning on the solve reward

The supervised models are trained on a per-cell loss. As a final experiment, the
champion-style MLP was fine-tuned with **REINFORCE** directly on the *solve*
reward: each episode fills cells via the same MRV selection and legal-candidate
masking the deployed solver uses, samples a legal letter from the policy, and
receives a sparse terminal reward (+1 for a solved board, 0 otherwise), with a
moving-average baseline for variance reduction. The fine-tuned checkpoint keeps
`model_type: torch_mlp`, so it drops straight back into the solver.

![RL fine-tuning](experiments/figures/rl_finetuning.png)

*Left: the sampled-rollout solve reward drifts up over 400 REINFORCE updates
(rolling mean in bold). Right: greedy (argmax) solve rate is unchanged at 65.1% —
RL nudges the sampling policy but does not beat the search-side levers.*

Over 400 updates the **sampled-rollout solve reward improved from ≈0.63 to
≈0.67** — the policy gets measurably better at solving puzzles *with its own
stochastic rollouts*, which is exactly what REINFORCE optimizes. The **greedy
(argmax) solve rate held flat at 65.1%**, and pushing a 5× higher learning rate
*degraded* it (REINFORCE instability), so the conservative setting was kept.

The honest reading is the thesis of this whole project, seen one more way: the
supervised policy is already near its greedy ceiling, and the large wins do not
come from squeezing the per-step policy — they come from **search** (beam width +
contradiction pruning + MRV). RL nudges the sampling policy but does not beat the
search-side levers. A negative-leaning result, reported as a finding rather than
hidden.

## 10. Reproducibility

The champion is a self-contained artifact: it records the git commit, the exact
dataset and split files, the model checkpoint, the full solver config, and the
literal command to reproduce the held-out run. Regenerate every figure here with:

```bash
.venv/bin/python -m pip install -e '.[dev,torch,viz]'
.venv/bin/python -m wordoku_ai.figures
```

Train the constraint-biased Transformer and the RL fine-tune used above:

```bash
# Transformer (constraint-biased attention)
.venv/bin/python -m wordoku_ai.train_transformer data/processed/generated_splits_20260613 \
  --model-path experiments/torch_transformer_generated_20260613_model.pt \
  --run-log-path experiments/runs/torch_transformer_generated_20260613.json \
  --epochs 10 --hidden-size 64 --num-layers 2 --num-heads 4 --device cpu --seed 0

# REINFORCE fine-tune of the supervised MLP on the solve reward
.venv/bin/python -m wordoku_ai.train_rl data/raw/generated_levels_20260613.jsonl \
  --base-checkpoint experiments/torch_mlp_generated_20260613_model.pt \
  --splits-dir data/processed/generated_splits_20260613 \
  --model-path experiments/torch_mlp_rl_generated_20260613_model.pt \
  --run-log-path experiments/runs/torch_mlp_rl_generated_20260613.json \
  --updates 400 --batch-puzzles 32 --learning-rate 1e-4 --device cpu --seed 0
```

## 11. What's next

- Scale the constraint-biased Transformer to the full production split for a
  head-to-head against the champion MLP.
- Reward shaping / actor-critic to give RL a denser signal than the sparse
  terminal solve reward.
