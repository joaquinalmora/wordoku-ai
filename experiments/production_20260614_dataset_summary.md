# Production Dataset Export - 2026-06-14

## Export

The fresh dataset was generated from the production Wordoku app repo using the
production Swift generation, solving, and validation path.

Command run from `/Users/joaquinalmora/Desktop/ubc/projects/wordoku`:

```bash
./scripts/export_wordoku_dataset.sh --per-difficulty 5000 --output /Users/joaquinalmora/Desktop/ubc/projects/wordoku-ai/data/raw/wordoku-production-15000-20260614.jsonl --seed 12345
```

Output:

- Raw JSONL: `data/raw/wordoku-production-15000-20260614.jsonl`
- Records: 15000
- Size: 56301654 bytes, about 54 MB
- Easy: 5000
- Medium: 5000
- Hard: 5000

The raw export is intentionally ignored by Git.

## Validation

Research-side validation command:

```bash
python3 -m wordoku_ai.data data/raw/wordoku-production-15000-20260614.jsonl
```

Result:

- Valid: true
- Error count: 0
- Duplicate IDs: 0
- Duplicate puzzle-cell signatures: 0

The importer now accepts the production exporter schema directly. It normalizes
`puzzleCells`, `solutionCells`, and sparse `givens` objects into the canonical
research-side nested `puzzle.cells`, `solution.cells`, and `puzzle.givensMask`
shape used by the existing preprocessing, training, and solve-evaluation code.

## Preprocess

Command:

```bash
python3 -m wordoku_ai.preprocess data/raw/wordoku-production-15000-20260614.jsonl data/processed/wordoku-production-15000-20260614_examples.jsonl
```

Result:

- Puzzle records: 15000
- Supervised examples: 713055
- Output: `data/processed/wordoku-production-15000-20260614_examples.jsonl`

The processed examples are intentionally ignored by Git.

## Split

Command:

```bash
python3 -m wordoku_ai.split data/processed/wordoku-production-15000-20260614_examples.jsonl data/processed/wordoku-production-15000-20260614_splits --seed 7
```

Puzzle records:

- Train: 12000
- Validation: 1500
- Test: 1500

Examples:

- Train: 570924
- Validation: 71169
- Test: 70962

## Completed h256 Retraining

This records the completed retraining, validation selection, and final held-out
test run for the production-15000 dataset.

Results:

1. The failure-mining source report was
   `experiments/runs/wordoku-production-15000-20260614_val_beam8_solve_report.json`
   (beam8, max_nodes 2000, 1314/1500 solved, solve_rate 0.876).
2. Failure mining produced
   `data/processed/wordoku-production-15000-20260614_failure_examples_val.jsonl`
   with 186 records and 600 examples.
3. The augmented split was
   `data/processed/wordoku-production-15000-20260614_splits_failure_augmented`
   with 571524 train examples.
4. The h256 MLP training command completed successfully with best_epoch 11,
   best_val_accuracy 0.5961443887085669, total_train_seconds
   650.4668687079975, and supervised accuracy train 0.6604167104093617 / val
   0.5961443887085669 / test 0.601716411600575.
5. Validation sweeps selected temperature 1.0, beam_width 32, max_nodes 8000
   after the temp1.5 sweep solved 1480/1500 and the temp1.0 sweep solved
   1481/1500 on validation.
6. The final held-out test run was
   `experiments/runs/wordoku-production-15000-20260614_h256_test_final_beam32_temp10.json`
   and `.md`, which solved 1453/1500 puzzles with solve_rate 0.9686666666666667;
   easy 1.0, medium 1.0, hard 0.9050505050505051; stuck_no_candidates 47.
7. The recorded champion artifact is `experiments/champion_20260614.json`,
   created from the already completed final test sweep without rerunning the
   held-out test split.

## Search Pruning Follow-up

The next research investigation found that the main remaining bottleneck was
not larger model capacity. The champion model already placed the correct legal
value in the top 3-5 candidates very often, while failed beam paths were mostly
late contradictions.

A default-compatible solver ablation added optional immediate contradiction
pruning: if any blank cell in a beam state has zero legal candidates, that branch
is pruned immediately instead of continuing to occupy beam slots.

Validation-only result on the same h256 checkpoint:

- Prior selected policy: beam32, max_nodes 8000, temperature 1.0, no pruning,
  1481/1500 validation solved.
- Pruned policy: beam32, max_nodes 8000, temperature 1.0,
  `--prune-contradictions`, 1500/1500 validation solved.
- Pruned beam32 also reduced average model calls from about 277.09 to 98.08 on
  validation.

One held-out test run was then made for the selected pruned policy:

- Output: `experiments/runs/wordoku-production-15000-20260614_h256_test_prune_final_beam32_temp10.json`
  and `.md`.
- Result: 1493/1500 solved, solve_rate 0.9953333333333333; easy 1.0, medium
  1.0, hard 0.9858585858585859.
- Remaining failures: 7 hard puzzles, all `contradiction_pruned`.
- Recorded solver artifact: `experiments/champion_20260616.json`.

The adaptive follow-up policy was later promoted after fresh generated hard-puzzle
validation supported the fallback and one formal production held-out test run was
made:

- Output: `experiments/runs/wordoku-production-15000-20260614_h256_test_adaptive_final_temp10.json`
  and `.md`.
- Policy: adaptive pruned beam32->64->128, temperature 1.0, MRV cell selector,
  log-probability scoring.
- Result: 1500/1500 solved, solve_rate 1.0; easy 1.0, medium 1.0, hard 1.0.
- Fallback usage: beam64 was attempted on 7 records; beam128 was attempted on 2.
- Recorded solver artifact: `experiments/champion_20260617.json`.

Post-pruning challenger validation sweeps did not improve the selected policy:
rank020, rank005, and the targeted-failure model each solved 1499/1500
validation puzzles at pruned beam32, while the champion solved 1500/1500.

Diagnostic-only analysis of the 7 held-out failures found that wider pruned beam
search with the same champion can solve them (`beam64` solved 5/7; `beam128`
solved 7/7). This supports the search-width/path-ordering diagnosis, but it is
not treated as a new selected test policy because it was measured on the held-out
failure subset after the official test run.

## Next Step

The first fresh generated hard-puzzle follow-up is complete. The Wordoku app
exporter produced `data/raw/wordoku-hard-fresh-20260617.jsonl` with 1000 fresh
hard puzzles, split into 800 train / 100 validation / 100 test records. On the
fresh hard validation split, the current champion with pruned beam32 solved
100/100. Wider pruned beams also solved 100/100 but cost slightly more: beam32
averaged 205.06 model calls, beam64 averaged 216.37, and beam128 averaged 217.86.

That result does not justify adaptive beam fallback yet. Keep the fixed pruned
beam32 champion policy for now. If more evidence is needed, generate a larger or
harder non-test batch and evaluate adaptive pruned beam width, move ordering, or
learned move scoring there before any further held-out test runs.

A larger fresh hard-puzzle follow-up was then generated as
`data/raw/wordoku-hard-fresh-5000-20260617.jsonl` with 5000 hard puzzles, split
into 4000 train / 500 validation / 500 test records. On that fresh validation
split, fixed pruned beam32 solved 495/500 at 190.174 average model calls, fixed
pruned beam64 solved 498/500 at 204.41 calls, and fixed pruned beam128 solved
500/500 at 213.372 calls. The implemented adaptive sweep policy
`adaptive:32:8000,64:16000,128:32000` solved 500/500 at 206.144 average calls by
retrying beam64 on 5 beam32 failures and beam128 on the 2 remaining failures.

This supported adaptive beam fallback as a candidate policy for hard generated
puzzles. A separate promotion decision was made, and the adaptive policy was then
evaluated once on the production held-out split. It solved 1500/1500 and is now
recorded as `experiments/champion_20260617.json`.
