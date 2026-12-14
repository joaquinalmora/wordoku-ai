# Wordoku results

**Deterministic backtracking solved all 1,500 new puzzles at an 8,000-expansion cap.** The three adaptive beam policies finished within two solves of each other. The neural policy made 54,558 predictor calls and took 5.18 seconds on the local Mac CPU.

## Current and previous benchmarks

Both columns contain 1,500 puzzles. The previous run used seed 20261215 and checked for contradictions after the beam cut. The new run used seed 20261216 and discarded contradictory children before the cut. Because the puzzles changed, differences between columns cannot isolate the effect of the fix.

| Search | Previous uniform | New uniform | Previous LCV | New LCV | Previous neural | New neural |
|---|---:|---:|---:|---:|---:|---:|
| Beam 2 | 607 | 648 | 694 | 688 | 640 | 642 |
| Beam 8 | 1,109 | 1,147 | 1,143 | 1,179 | 1,111 | 1,138 |
| Beam 32 | 1,405 | 1,415 | 1,418 | 1,426 | 1,402 | 1,412 |
| Adaptive | 1,482 | 1,488 | 1,493 | 1,490 | 1,487 | 1,489 |

Backtracking solved 1,023, 1,375 and 1,500 in the previous run at caps of 150, 500 and 8,000. The new counts were 1,063, 1,396 and 1,500. Both runs also solved all puzzles at 56,000.

[Previous results](experiments/clean/test.json) · [Previous manifest](experiments/clean/manifest.json) · [Current results](experiments/pruned/test.json) · [Current manifest](experiments/pruned/manifest.json)

## What pruning changed

Each placement removes its letter from the domains of adjacent blanks in its row, column and box. If any domain becomes empty, the solver discards that child immediately. Only viable children compete for the next beam. Previously a high-scoring dead board could displace the correct path. Two regression puzzles now solve, neural beam 8 on validation puzzle 21 and uniform beam 2 on puzzle 26.

The same 500 validation puzzles allow a paired comparison. Training reproduced the same best epochs and validation accuracies. With the augmented model, beam 8 went from 367 to 376 solves, gaining 11 and losing two. Beam 32 went from 470 to 474. Adaptive neural stayed at 498 with the same two misses. Earlier pruning can change which viable paths survive later cuts. LCV at width 2 dropped from 202 to 201. [Previous validation](experiments/clean/validation.json) · [Current validation](experiments/pruned/validation.json)

## Expansion limits at fixed width

The old 150, 500 and 8,000 limits at widths 2, 8 and 32 never stopped a beam run. With at most 58 blanks, width 2 can expand at most 1 + 57 × 2 = 115 boards. Those comparisons measured beam width. The new experiment holds width at 8 while varying the cap. Each cell gives solves followed by the number stopped by the cap.

| Expansion cap | Uniform | Least constraining (LCV) | Neural |
|---|---:|---:|---:|
| 75 | 462 / 1,033 | 462 / 1,037 | 462 / 1,032 |
| 150 | 814 / 594 | 808 / 615 | 806 / 599 |
| 500 | 1,147 / 0 | 1,179 / 0 | 1,138 / 0 |

The remaining failures exhausted the surviving search paths. At 150 expansions, backtracking solved 1,063 and hit the cap on 437. An expansion counts a selected blank and its candidate children. Work per expansion varies by policy.

## Full frozen comparison

All rows use the same 1,500 new boards. Expansions, predictor calls and wall time are totals. Branch top 1 is the fraction of eligible decisions where the first choice matched the key, with the number of decisions in parentheses.

| Policy | Search | Cap | Solved | Rate | Expansions | Calls | Wall (s) | p95 (ms) | Branch top 1 (n) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | Beam 2 | 150 | 648 | 43.20% | 75,989 | 0 | 0.38 | 0.31 | 51.94% (3,381) |
| LCV | Beam 2 | 150 | 688 | 45.87% | 79,695 | 0 | 0.42 | 0.35 | 60.60% (3,721) |
| Neural | Beam 2 | 150 | 642 | 42.80% | 76,426 | 7,743 | 0.85 | 1.08 | 53.48% (3,347) |
| Uniform | Beam 8 | 75 | 462 | 30.80% | 103,214 | 0 | 0.51 | 0.38 | 51.43% (4,622) |
| LCV | Beam 8 | 75 | 462 | 30.80% | 103,246 | 0 | 0.55 | 0.46 | 60.48% (4,707) |
| Neural | Beam 8 | 75 | 462 | 30.80% | 103,232 | 13,973 | 1.33 | 1.94 | 53.32% (4,636) |
| Uniform | Beam 8 | 150 | 814 | 54.27% | 164,458 | 0 | 0.70 | 0.66 | 51.19% (5,095) |
| LCV | Beam 8 | 150 | 808 | 53.87% | 165,330 | 0 | 0.76 | 0.77 | 60.38% (5,267) |
| Neural | Beam 8 | 150 | 806 | 53.73% | 164,458 | 18,604 | 1.81 | 2.86 | 53.20% (5,126) |
| Uniform | Beam 8 | 500 | 1,147 | 76.47% | 194,634 | 0 | 0.80 | 0.90 | 51.15% (5,159) |
| LCV | Beam 8 | 500 | 1,179 | 78.60% | 199,740 | 0 | 0.86 | 1.02 | 60.36% (5,358) |
| Neural | Beam 8 | 500 | 1,138 | 75.87% | 195,270 | 19,339 | 1.95 | 3.26 | 53.22% (5,195) |
| Uniform | Beam 32 | 8,000 | 1,415 | 94.33% | 359,970 | 0 | 1.33 | 2.52 | 50.95% (6,023) |
| LCV | Beam 32 | 8,000 | 1,426 | 95.07% | 363,289 | 0 | 1.43 | 2.83 | 60.74% (6,054) |
| Neural | Beam 32 | 8,000 | 1,412 | 94.13% | 360,782 | 33,993 | 3.36 | 8.10 | 53.49% (6,010) |
| Uniform | Adaptive | Per attempt | 1,488 | 99.20% | 508,196 | 0 | 1.86 | 4.14 | 50.88% (6,179) |
| LCV | Adaptive | Per attempt | 1,490 | 99.33% | 497,891 | 0 | 2.14 | 4.32 | 60.64% (6,179) |
| Neural | Adaptive | Per attempt | 1,489 | 99.27% | 516,522 | 54,558 | 5.18 | 12.49 | 53.57% (6,173) |
| Uniform | Backtracking | 75 | 693 | 46.20% | 98,691 | 0 | 0.46 | 0.35 | 51.16% (3,704) |
| Uniform | Backtracking | 150 | 1,063 | 70.87% | 141,951 | 0 | 0.60 | 0.61 | 50.85% (4,468) |
| Uniform | Backtracking | 500 | 1,396 | 93.07% | 215,359 | 0 | 0.84 | 1.68 | 51.04% (5,605) |
| Uniform | Backtracking | 8,000 | 1,500 | 100.00% | 293,126 | 0 | 1.09 | 2.21 | 50.91% (6,189) |
| Uniform | Backtracking | 56,000 | 1,500 | 100.00% | 293,126 | 0 | 1.31 | 2.63 | 50.91% (6,189) |

[Solve rate chart](experiments/figures/solve_rate.svg) · [Latency chart](experiments/figures/p95_solve_seconds.svg) · [Per-puzzle test records](experiments/pruned/records/test)

## Interpreting the numbers

- Adaptive neural solved three puzzles uniform missed and missed two that uniform solved. Against LCV it gained three and lost four. This is weak evidence for differences in solve rate. LCV ranked the reference letter first more often on the branches it visited.
- The neural policy solved 1,412 on its first attempt. Of the 88 retries, 31 required the third width. Nine of the 11 failures targeted 23 clues and two targeted 27.
- Of 516,522 adaptive neural expansions, 461,964 (89.44%) were forced. Skipping those calls left 54,558 actual predictor calls. The policy ranked the key first at 3,307 of 6,173 eligible branches.

## Measurement

All policies use minimum remaining values, deterministic ties and immediate contradiction pruning. A node expansion selects a blank and considers its legal children. Forced choices have weight one. Uniform gives legal letters equal weight. LCV normalizes the reciprocal of one plus the number of blank peers that would lose each letter. The H256 MLP scores legal candidates at temperature 1. Beam scores add log probabilities. Depth-first search visits letters in index order.

Adaptive search restarts from the givens after failure. Widths 32, 64 and 128 have separate expansion caps of 8,000, 16,000 and 32,000. Counts and latency include all attempts.

Branch accuracy counts each distinct board and selected cell once per puzzle across retries, only when at least two letters are legal and the prefix agrees with the reference. This filter runs after search. Different policies reach different states, so this metric describes decisions along each policy's own search. Predictor calls include repeated and off-reference states.

Wall time covers the evaluation loop including scoring, excluding model loading and report serialization. The p95 is the nearest-rank 95th percentile of per-puzzle search time. These are single measurements on a local arm64 Mac CPU with one PyTorch evaluation thread. They establish no phone latency or timing variance.

## Selection and separation

The original production split used seed 7. Training used its 12,000 training puzzles only. Both MLP fits used seed 0, Adam, learning rate 0.001, batches of 256 and 20 epochs. The first fit used 570,924 examples. Mining its training errors added 7,294 rows for the second fit. The best validation checkpoints were epochs 4 and 5 respectively. Accuracy across 26,593 blank-cell examples was 40.72% and 40.95%. These examples differ from the branching decisions above.

| Validation solver | Beam 2 | Beam 8, cap 75 | Beam 8, cap 150 | Beam 8, cap 500 | Beam 32 | Adaptive |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 185 | 145 | 257 | 381 | 465 | 496 |
| LCV | 201 | 145 | 258 | 391 | 478 | 497 |
| Base H256 | 205 | 145 | 263 | 377 | 473 | 496 |
| H256 with training errors | 205 | 145 | 259 | 376 | 474 | 498 |

The [validation cohort](experiments/pruned/data/validation.jsonl) was regenerated from seed 20261214. Selection compared neural solve counts in order of adaptive, beam 32, beam 8 at cap 500 and beam 2, with ties going to the base model. The augmented fit won on adaptive solves. Only that checkpoint entered the [frozen comparison](experiments/pruned/selection.json).

After selection, the [generator](src/wordoku_ai/generate.py) created [1,500 new test boards](experiments/pruned/data/benchmark.jsonl) with seed 20261216. It randomized full grids and removed clues while retaining uniqueness. Each target of 32, 27 or 23 clues got 500 boards. Some boards retained more clues to preserve uniqueness. Independent enumeration checked all 2,000 validation and test boards and their keys. Generation excluded matching IDs, puzzles and solutions across six local exports, the prior validation and test sets and the current validation cohort. This includes equivalent letter renamings. Spatial symmetries were not canonicalized.

One invocation evaluated the 23 frozen configurations. The [receipt](experiments/pruned/receipt.json) binds the final log to its manifest. Each configuration links to compressed per-puzzle records for recomputing the latency percentile, branch counts and solve totals. This is one training seed and one generator. Both published test sets are now consumed.

## Earlier production experiments

The production test recorded 1,453/1,500 for neural beam 32, 1,493 with pruning and 1,500 with adaptive search. These results are retrospective.

The earlier fit included 600 examples mined from 186 validation puzzles under synthetic IDs. Removing those parents from the archived validation comparison leaves the promoted model and all three challengers tied at 1,314/1,314. This is a subset check on existing predictions. The original fit completed 20 epochs and selected epoch 11. Its reported 60.17% test accuracy pooled blank cells.

After inspecting the seven pruned beam 32 test misses, wider beams recovered five at width 64 and all seven at 128. The subsequent adaptive run reused those widths and puzzles. Its reported call count was an expansion proxy. The [historical champion](experiments/champion_20260617.json) names revision 6090d3f, which lacks the recorded search options.

[Network-free reruns](experiments/clean/retrospective.json) solved all 1,500 production validation and 500 fresh-hard validation puzzles with adaptive uniform ranking. About 94.3% of production validation expansions were forced. The earlier unpruned beam 32 selector comparison solved 1,481 with MRV, 313 with first-empty and 10 with most-options, a roughly 148-fold ratio between the extremes. Earlier CNN, graph, Transformer and reinforcement-learning experiments remain in the [archive](experiments/runs). None took part in the new final comparison.
