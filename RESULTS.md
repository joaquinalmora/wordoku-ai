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

## Released Sudoku solvers

**Backtracking solved all 1,500 puzzles and was about five times faster than adaptive neural search** by mean solve time (0.685 vs 3.399 ms). On paired boards, adaptive neural search solved three puzzles that LCV missed and missed four that LCV solved. That gives little evidence of a benefit from learned ranking on this benchmark.

The 89.44% forced share counts expansions. The [per-puzzle records](experiments/pruned/records/test/mlp-adaptive.jsonl.gz) show that 1,221 puzzles still used the network, including all 11 misses, which took 523–1,003 predictor calls each. The forced share alone cannot explain the small difference in solves.

| Solver | Solved / 1,500 | Rate | Mean ms | p95 ms |
|---|---:|---:|---:|---:|
| tdoku (Rosetta) | 1,500 | 100% | 0.0028 | 0.0045 |
| fast_solv_9r2 (Algorithm X with dancing links) | 1,500 | 100% | 0.0085 | 0.0120 |
| Norvig (Python propagation and search) | 1,500 | 100% | 1.291 | 2.761 |
| [OR-Tools CP-SAT](https://github.com/google/or-tools/blob/v9.14/examples/python/sudoku_sat.py) | 1,500 | 100% | 1.528 | 2.621 |
| [SudokuDiT](https://github.com/tchauffi/nonet/blob/bd7b66ab150674565c7deff8d3ae32d588b9bfb8/web/lib/solver.ts) (pretrained, no search) | 1,280 | 85.33% | 20.572 | 43.424 |
| [TRM-MLP](https://huggingface.co/jgalego/trm-sudoku-extreme/tree/30156fa12589440ab3c89ac2de1472e49335a8aa) (pretrained, no search) | 1,497 | 99.80% | 800.252 | 878.599 |
| [TRM trained on Wordoku](experiments/trm_wordoku_01/pruned.json) (8 steps, no search) | 1,468 | 97.87% | 52.355 | 53.844 |
| Wordoku backtracking, cap 8,000 (recorded) | 1,500 | 100% | 0.685 | 2.211 |
| Wordoku adaptive uniform (recorded) | 1,488 | 99.20% | 1.184 | 4.140 |
| Wordoku adaptive LCV (recorded) | 1,490 | 99.33% | 1.370 | 4.324 |
| Wordoku adaptive neural (recorded) | 1,489 | 99.27% | 3.399 | 12.487 |

The [script and setup](experiments/pruned/compare_solvers.py) map indices 0–8 to digits 1–9 and check all 81 digits against each unique key. External solvers get one board at a time on one Mac CPU thread, with no search cap. SudokuDiT iteratively fills confident cells at threshold 0.999 without retries. Times include failures, decoding and CP model construction, excluding startup, I/O and checking. The [results file](experiments/pruned/comparison.json) includes medians and imports Wordoku search times from the [original run](experiments/pruned/test.json). Separate runs, languages and x86 translation limit speed comparisons.

**Published results use different puzzles and protocols.** [Norvig](https://norvig.com/sudoku.html) solved 95/95 top95 puzzles in 40 ms each on average. [Dillon’s benchmarks](https://github.com/t-dillon/tdoku/tree/af426180dc53aef89b82868e7b3fdfcf42165654) report 2.7 µs for tdoku and 26.8 µs for fast_solv on 17-clue puzzles, rising to 41.7 and 443.2 µs on forum puzzles rated 11+.

Learned guidance has sped up some classical solvers. On 1,500 forum-hard puzzles, [DiBS, Table 1](https://arxiv.org/pdf/2606.06518#page=5) reports that GPU-assisted guidance cut total time by 15.79% for JaCoP and 7.99% for Gecode. CP-SAT explored 7.3% fewer branches with almost no time savings (23.75 to 23.72 seconds).

| Learned solver | Published whole-board result | Training scale |
|---|---|---|
| [Recurrent Relational Network](https://arxiv.org/pdf/1711.08028) | 96.6% at 64 steps on the 1,000 test cases with 17 givens | 300,000 updates × 256 boards |
| [SATNet](https://proceedings.mlr.press/v97/wang19e/wang19e.pdf) | 98.3% on 1,000 symbolic puzzles after training on 9,000 | 172 minutes on a GTX 1080 Ti |
| [HRM and TRM-MLP](https://arxiv.org/pdf/2510.04871#page=8) | 55.0% and 87.4% on Sudoku-Extreme (1,000 training puzzles before augmentation, ~423,000 test) | [HRM demo](https://github.com/sapientinc/HRM) ~10 hours on a laptop RTX 4070, [TRM](https://github.com/SamsungSAILMontreal/TinyRecursiveModels) ~18 L40S hours |
| [Causal Transformer](https://arxiv.org/pdf/2409.10502) | 87.18% greedy, 94.21% at beam 5 on 100,000 puzzles filtered for seven solving techniques | 4 million updates × 64 puzzles |
| [SudokuDiT](https://huggingface.co/tchauffi/sudoku-dit) | 94.3% exact, 99.8% valid on held-out Ritvik19 puzzles, some with multiple solutions | ~50,000 updates × 256 puzzles |

The independent 5M-parameter [jgalego TRM-MLP checkpoint](https://huggingface.co/jgalego/trm-sudoku-extreme/blob/30156fa12589440ab3c89ac2de1472e49335a8aa/README.md) reports 86.8% exact accuracy on 422,786 Sudoku-Extreme puzzles. On the full Wordoku set it solved eight more puzzles than adaptive neural search, averaging 0.80 seconds per puzzle. Its standalone loader ran in CPU float32 for all 16 steps without early stopping, search or retries.

The [RRN](https://github.com/rasmusbergpalm/recurrent-relational-networks), [SATNet](https://github.com/locuslab/SATNet) and [causal model](https://github.com/kulinshah98/llm-reasoning-logic-puzzles) instructions describe training without linking ready Sudoku weights. The [HRM evaluation script](https://github.com/sapientinc/HRM/blob/main/evaluate.py) uses CUDA.

**Next experiment.** Keep backtracking for completion. Spend one or two engineering days comparing hint accuracy and coverage against LCV and forced singles on identical partial boards. Freeze the confidence threshold on validation and use fresh test seeds. This costs no GPU credit.

A search-free model pilot could take a week of engineering. At [RunPod’s quoted $1.09/hour](https://www.runpod.io/gpu-models/l40s), $9 buys about 8.3 L40S hours before storage. The full TRM recipe would cost about $19.62. To fit the credit, RRN would need to average under 99 ms per update and the causal model under 7.4 ms, even before evaluation. Neither throughput was measured here.

## TRM trained on Wordoku

**The Wordoku TRM solved 1,480 of 1,500 new puzzles (98.67%).** The released Sudoku TRM solved 1,498 (99.87%) on the same puzzles. Both had to match all 81 cells exactly, including the givens.

The [training run](experiments/trm_wordoku_01/training_receipt.json) used 12,000 original puzzles with 32 versions each, including the original. It completed 325,000 updates on an RTX 4090 and saved an exponential moving average (EMA) of the weights every 5,000 updates.

On the [500 pruned validation puzzles](experiments/trm_wordoku_01/validation.json), the best solve counts across the 65 exports were 139 at one step, 412 at two, 476 at four and 493 at eight. Selection favored the most exact solves, then fewer steps, then the earliest update. Updates 165,000 and 170,000 tied at 493 with eight steps. The [frozen choice](experiments/trm_wordoku_01/selection.json) was `ema-165000.pt` (SHA-256 `27730c23f31d17956a09b6e2154157c3f0dde163ee8fdb87f596f51cf8a23242`). The released model scored 499/500 at its best depth of 16.

After freezing both choices, the [one-time test](experiments/trm_wordoku_01/test.json) used seed 20261217 to generate 500 puzzles for each clue target of 32, 27 and 23. Every puzzle ran for the full eight or 16 steps without early stopping, search or retries. On one Mac CPU thread in FP32, the Wordoku model averaged 58.76 ms per puzzle and the released model averaged 672.95 ms. These times divide total scoring time, including encoding and checking, by 1,500. Both models ran in batches of 16. The [receipt](experiments/trm_wordoku_01/receipt.json) links the selection and test results.

On the existing pruned benchmark (seed 20261216), the [same frozen model](experiments/trm_wordoku_01/compare_pruned.py) solved 1,468/1,500, 21 fewer than adaptive neural search and 22 fewer than adaptive LCV. It averaged 52.355 ms per board against 3.399 ms for adaptive neural search. The [solver comparison above](#released-sudoku-solvers) uses one board per call and includes failures.

## Earlier production experiments

The production test recorded 1,453/1,500 for neural beam 32, 1,493 with pruning and 1,500 with adaptive search. These results are retrospective.

The earlier fit included 600 examples mined from 186 validation puzzles under synthetic IDs. Removing those parents from the archived validation comparison leaves the promoted model and all three challengers tied at 1,314/1,314. This is a subset check on existing predictions. The original fit completed 20 epochs and selected epoch 11. Its reported 60.17% test accuracy pooled blank cells.

After inspecting the seven pruned beam 32 test misses, wider beams recovered five at width 64 and all seven at 128. The subsequent adaptive run reused those widths and puzzles. Its reported call count was an expansion proxy. The [historical champion](experiments/champion_20260617.json) names revision 6090d3f, which lacks the recorded search options.

[Network-free reruns](experiments/clean/retrospective.json) solved all 1,500 production validation and 500 fresh-hard validation puzzles with adaptive uniform ranking. About 94.3% of production validation expansions were forced. The earlier unpruned beam 32 selector comparison solved 1,481 with MRV, 313 with first-empty and 10 with most-options, a roughly 148-fold ratio between the extremes. Earlier CNN, graph, Transformer and reinforcement-learning experiments remain in the [archive](experiments/runs). None took part in the new final comparison.
