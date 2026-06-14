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

## Stop Point

This is the clean stopping point before retraining. No model was trained on the
new 15000-record dataset yet.

Next steps:

1. Train the current h256 MLP recipe on
   `data/processed/wordoku-production-15000-20260614_splits`.
2. Select temperature and beam width on the new validation split only.
3. Run the new test split once for the selected configuration.
4. Compare against the old 97/106 champion as a historical baseline, not as a
   tuning target.
5. If the h256 recipe plateaus, implement search-aware/ranking-loss training
   before increasing model size again.
