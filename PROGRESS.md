# Progress log — architecture bake-off + RL

Living status doc so this work is resumable. Newest status at the top of each
section. Dates are absolute.

## Current focus
Adding a **Transformer** architecture (constraint-biased self-attention) to the
existing MLP / CNN / constraint-graph lineup, then a controlled bake-off, then
RL fine-tuning of the best supervised policy.

## Status board

| Step | Item | State |
|------|------|-------|
| 1 | `train_transformer.py` model + trainer (constraint-biased attention) | ✅ done |
| 2 | Wire `torch_transformer` into `solve_eval.load_torch_predictor` | ✅ done |
| 3 | Register in `report.py` training-run grouping | ✅ done |
| 4 | CLI entry `wordoku-train-transformer` in `pyproject.toml` | ✅ done |
| 5 | Tests mirroring `test_train_graph.py` (7 tests, all pass) | ✅ done |
| 6 | Train transformer on `generated_splits_20260613` (10 epochs, bake-off footing) | ✅ done |
| 7 | Solve sweep (greedy/beam4/beam8) on generated test ids | ✅ done |
| 8 | Architecture bake-off figure + table in `figures.py` / `RESULTS.md` | ✅ done |
| 9 | (stretch) full production-15000 transformer train (background, ~95 min CPU) | deferred |
| 10 | RL fine-tuning module (`train_rl.py`, REINFORCE, 4 tests pass) | ✅ done |
| 11 | RL fine-tune run (generated, 400 updates) + figure + `RESULTS.md` | ✅ done |

**ALL STEPS COMPLETE.** Full suite: 121 passed, 5 skipped. 10 figures rendered.

### RL result (honest)
400-update REINFORCE fine-tune: sampled-rollout solve reward improved
0.63 → 0.67; greedy (argmax) solve held flat at 65.1%. A 5× higher learning rate
*degraded* greedy (0.65 → ~0.64), so the conservative rate was kept. Reading:
the supervised policy is near its greedy ceiling; the real gains come from search
(beam + pruning + MRV), not from squeezing the per-step policy — same lesson as
the bake-off and ablations. Reported as a finding, not hidden.

**RL module:** `train_rl.py` — REINFORCE on the terminal solve reward, MRV cell
selection + legal-candidate masking (same as the deployed solver), EMA baseline.
Fine-tuned checkpoint keeps `model_type: torch_mlp` so it drops back into the
solver. Reproduces the supervised baseline greedy solve rate (~0.62 on a 50-puzzle
val subset) before fine-tuning. Smoke run: 10 updates in ~5 s on CPU.
Full run (400 updates, batch 32, lr 1e-4) running in background.

## Bake-off result (generated, 106 test puzzles, identical beam search)

| Architecture | Per-cell acc (test) | Beam 8 solve |
|---|---|---|
| MLP | 48.8% | 82.1% |
| Board CNN | 45.4% | 81.1% |
| Constraint GNN | 44.1% | 78.3% |
| **Transformer (constraint-biased)** | **52.3%** | **82.1%** |

Transformer = best per-cell predictor, ties MLP for top solve rate. Per-cell
accuracy spans 44–52% but solve rate clusters at 78–82% → search dominates
architecture choice (same lesson as the MRV/pruning ablations, model side).
Transformer trained in 199 s (10 epochs, hidden 64, 2 layers, 4 heads, CPU).

**Bake-off decision:** the fair 4-way comparison (MLP/CNN/GNN/Transformer) runs on
the **generated** split — the other three already have 10-epoch training runs and
matching greedy/beam4/beam8 solve sweeps on the same 106 test puzzles. Production
transformer training is a stretch goal, not required for the comparison.

**Timing observed:** transformer ~2,000 ex/s on CPU (~20 s/epoch on the 40k
generated split). Existing baselines on generated: MLP val 0.509 / beam8 solve
0.821; CNN 0.463 / 0.811; GNN 0.458 / 0.783.

## Design decisions
- **Constraint-biased attention:** reuse the 81×81 row/col/box peer structure as
  an additive attention bias (one learned scalar per layer, initialized to 0 so
  the model starts as vanilla self-attention and *learns* how much to weight
  peers). `constraint_bias=False` is kept as a clean ablation toggle.
- Reuse `cell_features_from_example` (81 cells × 11 features) and the
  `GraphWordokuDataset` data contract verbatim, so the transformer is a true
  drop-in for the existing solve/sweep/champion/figures pipeline.
- Checkpoint: `{"model_type": "torch_transformer", "hidden_size", "num_layers",
  "num_heads", "constraint_bias", "state_dict", ...}`.

## Conventions / scope
- All work stays inside `wordoku-ai/`. The sibling `wordoku/` Swift app is
  off-limits.
- CPU-only environment. Iterate on the small generated split first; run the full
  production train in the background.

## How to reproduce (filled in as steps land)
_TBD_
