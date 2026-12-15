# Wordoku AI

[![Tests](https://github.com/joaquinalmora/wordoku-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/joaquinalmora/wordoku-ai/actions/workflows/tests.yml)

**Deterministic backtracking solved all 1,500 fresh puzzles with zero neural calls.** With the same adaptive beam schedule, least-constraining-value ranking solved 1,490, the neural policy solved 1,489 and uniform ranking solved 1,488. The network took more than twice as long as either alternative. This benchmark gives little evidence that learning the letter order helps.

Wordoku here is a 9×9 Sudoku with nine distinct letters. Each row, column and 3×3 box must contain each letter once. The word defines the alphabet. Its letters can appear in any order. You can play [Wordoku on iOS](https://apps.apple.com/ca/app/wordoku/id6762939318).

| Frozen policy | Solved | Expansions | Neural calls | CPU wall time | p95 search |
|---|---:|---:|---:|---:|---:|
| Backtracking, 8,000 expansions per puzzle | 1,500 | 293,126 | 0 | 1.09 s | 2.21 ms |
| Adaptive least constraining | 1,490 | 497,891 | 0 | 2.14 s | 4.32 ms |
| Adaptive neural | 1,489 | 516,522 | 54,558 | 5.18 s | 12.49 ms |
| Adaptive uniform | 1,488 | 508,196 | 0 | 1.86 s | 4.14 ms |

These are single-run Mac CPU measurements on generated, uniquely solvable boards. [Results and methods](RESULTS.md) covers all 23 configurations, including fixed-width comparisons at binding expansion limits and the previous benchmark.

## Training a recursive model

We used validation results to select and freeze a 1.5M-parameter [Tiny Recursive Model (TRM) trained on Wordoku](RESULTS.md#trm-trained-on-wordoku) before generating the test puzzles. It solved 1,480 of 1,500 fresh puzzles (98.7%) without search. It averaged 58.76 ms per puzzle compared with 672.95 ms for the released 5M-parameter Sudoku TRM. On the benchmark above, it solved 1,468 puzzles, 21 fewer than adaptive neural search.

## Try the solver

From the repository root with [uv](https://docs.astral.sh/uv/) installed, run

```sh
uv run --python 3.13 --extra torch python -m wordoku_ai.champion
```

The command loads the bundled checkpoint and eight validation boards, checks their hashes and runs the frozen adaptive policy. The reference run solved **8/8 with 1,130 expansions and 53 model calls**. The demo never scores the final benchmark. The first install needs access to Python packages.

## Watch a search

Open [experiments/simulator/index.html](experiments/simulator/index.html) in a browser from the local checkout. On the first puzzle, choose **Next cut** to see a viable board fall outside the beam. Choose **Next retry** to watch uniform search restart at width 64. The second puzzle shows the neural policy widening too. The saved replay works offline.

For the local lab, run `uv run --python 3.13 --extra torch python -m wordoku_ai.lab` and open [localhost:8765](http://localhost:8765). In the Arena, select **Where the models disagree** to replay the two H256 checkpoints with the exact adaptive settings used on validation. Extra training jobs and archived model comparisons require local data and checkpoints.

## How it works

- [Search](src/wordoku_ai/search.py) chooses a blank with the fewest legal letters (MRV). It fills forced cells directly. At a branch it ranks legal letters uniformly, by the number of options removed from peers, or with a neural network.
- Every move updates the remaining legal letters. A child that leaves any blank with zero options is removed before the beam keeps the highest cumulative log scores. Adaptive search starts over with a wider beam after failure. Depth-first backtracking uses the same domains, MRV and pruning, with deterministic letter order.
- The engine receives no answer key. [Evaluation](src/wordoku_ai/solve_eval.py) checks completed boards and branch decisions afterwards. The simulator records events from that same engine.

## Development

```sh
uv run --python 3.13 --extra torch --extra dev python -m pytest -q
uv run --python 3.13 --extra torch python -m wordoku_ai.solve_sweep
uv run --python 3.13 python -m wordoku_ai.figures
```

The sweep defaults to the demo. Figures read sealed logs without solving any puzzles. The [manifest](experiments/pruned/manifest.json) records the source hashes, data, settings and environment. [Development log](DEV_LOG.md) explains the experiment sequence and the private inputs needed for full retraining.

The `clean` and `pruned` checkpoints predate training input hashing. Their file hashes identify the released weights. Neither checkpoint records which input snapshot produced those weights.

[Project ideas](IDEAS.md) covers hints, puzzle difficulty, generation and possible follow-up experiments.
