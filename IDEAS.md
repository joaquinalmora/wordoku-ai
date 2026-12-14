# Where I’d take Wordoku AI next

> These notes refer to the [first clean benchmark](experiments/clean/test.json). See [Results and methods](RESULTS.md) for the comparison with the later run.

**I’d turn this into a project about discovering when machine learning is useful in a shipped product.** The negative solver result is one of its strongest assets. You have a real application, a controlled experimental environment, and an opportunity to show engineering judgment that most undergraduate ML projects never demonstrate.

I would keep the solver research, make the browser demo the public centerpiece, and concentrate new ML work on puzzle difficulty and generation.

## What I found

I inspected both repositories, including the other worker’s in-progress changes, and ran read-only, in-memory analyses against the existing validation data.

### The newer benchmark strengthens the story

The [current results](RESULTS.md) already contain a fresh comparison.

| Solver | Solved out of 1,500 | Total CPU time |
|---|---:|---:|
| Backtracking | 1,500 | 1.14 s |
| Adaptive LCV | 1,493 | 2.03 s |
| Adaptive neural | 1,487 | 5.06 s |
| Adaptive uniform | 1,482 | 1.88 s |

The original 94.3% forced-expansion finding holds on production validation. The newer neural benchmark has 89.56% forced expansions.

Even at 150 expansions, backtracking solves 1,023 puzzles against the neural beam’s 640. That changes which research directions are worth pursuing.

### The hint opportunity is smaller than expected

I independently reproduced the 160 puzzles where naked and hidden singles stall.

| Difficulty | Validation puzzles | Stalled | Current hint allowance |
|---|---:|---:|---:|
| Easy | 503 | 1 | 3 |
| Medium | 511 | 24 | 1 |
| Hard | 486 | 135 | 0 |
| **Total** | **1,500** | **160** | |

The [difficulty configuration](../wordoku/wordoku/wordoku/Engine/WordokuLevel.swift) and [game session](../wordoku/wordoku/wordoku/ViewModels/GameSession.swift) enforce those limits.

**Only 25 of 1,500 validation puzzles reach this particular fallback while belonging to a hint-enabled difficulty.** Actual usage could be lower because players may already have spent their hints.

There is a more interesting finding, though.

I simulated revealing each possible correct letter at the first stall, then continuing with singles.

| Strategy | Puzzles subsequently completed by singles |
|---|---:|
| Current first-empty reveal | 108/160 |
| MRV reveal | 101/160 |
| Best possible single reveal | **160/160** |
| Best reveal outside the hidden word | **160/160** |

I also checked the separate 500-board research validation set. Of its 182 stalled puzzles, the first-empty reveal rescued 93, while the best single reveal rescued all 182.

These are exploratory simulations using known solutions, not results from human players or the Swift runtime. Nevertheless, they suggest a much better hint objective.

**Which one letter should we reveal to help the player finish independently?**

## Ranked opportunities

Scores are my judgment of relative payoff, from 1 to 5. Effort estimates are focused engineering days for one developer.

| Rank | Improvement | Research | Recruiting | Product | Demo | Effort | Risk |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | Optimal minimal-spoiler hints | 4 | 5 | 5 | 5 | 3–5d | Low |
| 2 | Interactive Astro portfolio demo | 3 | 5 | 3 | 5 | 3–5d | Low |
| 3 | Human-oriented difficulty grading | 5 | 5 | 5 | 4 | 5–10d | Medium |
| 4 | Generator shortcut and generalization study | 5 | 5 | 3 | 4 | 2–4d | Low |
| 5 | Difficulty-controlled puzzle generation | 4 | 5 | 5 | 4 | 5–8d | Medium |
| 6 | Explainable hint progression | 4 | 4 | 5 | 5 | 4–7d | Medium |
| 7 | Learned search value function | 5 | 5 | 2 | 4 | 5–8d | High |
| 8 | Common-state statistical benchmark | 5 | 4 | 2 | 3 | 2–4d | Low |
| 9 | Puzzle generator regression testing | 3 | 5 | 5 | 2 | 2–4d | Low |
| 10 | Frontier LLM comparison | 3 | 4 | 1 | 5 | 2–4d | Medium |
| 11 | Harder puzzles and constraint variants | 4 | 3 | 2 | 4 | 5–12d | High |

## Product and applied ML

### 1. Optimal minimal-spoiler hints

The [existing hint engine](../wordoku/wordoku/wordoku/Engine/WordokuHintEngine.swift) already knows the solution. Its fallback reveals the first empty cell.

At a stall, simulate each possible correct reveal and measure how much subsequent logical progress it enables. Prefer moves that preserve the hidden word, unlock simpler deductions and minimize additional assistance.

There are three interesting implementations to compare.

- **Exact lookahead** simulates singles after each candidate reveal.
- **Heuristic ranking** estimates which reveal opens the most opportunities.
- **Learned ranking** predicts the resulting progress in one inference pass.

The exact implementation supplies both a production baseline and training labels for the planned Core ML work.

**Success:** Maximize puzzles completed after one reveal, minimize hidden-word spoilers, and measure p95 latency on an actual iPhone. Only ship the learned version if it improves a meaningful device or user metric.

**Risk:** Exact lookahead may already be fast enough. That would be a useful engineering conclusion. The current Hard hint policy also deserves a separate product decision, perhaps through an optional practice mode.

### 2. Human-oriented difficulty grading

This is where I see the strongest opportunity for genuinely useful ML.

The app currently targets 40, 32 and 26 givens for Easy, Medium and Hard, alongside minimum box counts and uniqueness checks. Clue count is an incomplete difficulty measure.

Build an interpretable difficulty model using:

- Number of available logical moves at each step.
- Longest sequence of dependent deductions.
- Frequency of hidden singles, locked candidates and pairs.
- Number and depth of logical stalls.
- How much progress each hint unlocks.
- Candidate ambiguity throughout the solve.

There is good academic precedent. [Pelánek’s Sudoku difficulty research](https://arxiv.org/abs/1403.7373) evaluated more than 1,700 puzzles with human solving data and found that models of human solving activity performed particularly well.

Start with linear regression and gradient-boosted trees. Compare them against clue count and classical solver effort before introducing a neural model.

**Success:** Higher held-out Spearman correlation with human completion time, better prediction of hint usage, and fewer unexpectedly difficult Easy puzzles. A reasonable initial target is a 0.10 improvement in rank correlation over clue count.

**Risk:** The exports contain generated puzzles, not player behavior. The app’s [privacy policy](../wordoku/PRIVACY_POLICY.md) keeps progress and statistics on-device. Without separately consented human observations, call this *logical difficulty* and avoid claims about human difficulty.

### 3. Difficulty-controlled generation

Use the difficulty grader to improve the actual puzzle catalogue.

Generate multiple candidates per word, enforce the existing constraints, then choose puzzles with desirable solve experiences.

| Difficulty | Proposed experience |
|---|---|
| Easy | Solvable entirely through straightforward singles |
| Medium | Requires hidden singles and occasional eliminations |
| Hard | Requires deeper deductions with limited guessing |
| Expert | Deliberately challenging logical sequences |

The learned component could predict the quality of a proposed clue removal before spending time checking and grading the full resulting puzzle.

**Success:** Percentage of generated boards that meet their intended difficulty, generation time per accepted puzzle, technique diversity and uniqueness preservation.

**Risk:** Optimizing a single score can produce repetitive puzzles. Maintain diversity constraints and compare against ordinary generate-and-filter selection.

### 4. Explainable hints that teach

Extend the planned hint engine with progressive disclosure.

> **Look at the middle-left box.**  
> The letter A can only appear in its bottom row.  
> That eliminates A from the remaining cells in that row outside the box.

Offer the explanation before revealing a letter. Highlight the evidence directly on the board.

My exploratory simulation found that adding locked candidates and naked pairs allowed further logical progress on **63 of the 160 stalls**, and completed 27 without revealing anything.

A model could eventually rank several verified explanations by predicted usefulness or simplicity. Keep deduction validity deterministic.

**Success:** Percentage of stalls handled without a reveal, explanation correctness, subsequent independent moves and player preference.

**Risk:** More explanations can overwhelm casual players. Make the first interaction simple and let users expand the reasoning.

### 5. Generator regression testing

Build a quality gate shared conceptually between the Swift generator and Python research tooling.

Check uniqueness, valid solutions, repeatability, difficulty distributions, hidden-word placement, clue distribution and logical solvability across a fixed sample of seeds. Include letter permutations and valid Sudoku transformations.

**Success:** Catch deliberately introduced generator defects, reproduce a failure from its seed and detect changes in puzzle quality before releases.

**Risk:** Excessive runtime or brittle tests. Keep a small deterministic suite for ordinary development and reserve larger sampling for deliberate quality audits.

This is particularly valuable for SWE recruiting because it connects the research directly to production reliability.

## Research directions

### 6. Investigate a potential generator shortcut

This is the most interesting research finding beyond the hint analysis.

The [Swift generator](../wordoku/wordoku/wordoku/Engine/BoardGenerators.swift) places the hidden word in order along a row, column or diagonal before filling the grid. The neural input preserves the numerical identities of those letters.

I checked whether the visible givens alone identify which of the 20 possible lines contains the ordered word.

**They uniquely identify it on 1,115 of 1,500 production validation puzzles.**

On 98 of the 160 stalled puzzles, the line was uniquely identifiable. Filling that line according to the generator convention allowed singles to complete 80 of those 98.

That does not establish that the network learned this shortcut. It establishes that the shortcut exists in the distribution.

Run a controlled experiment:

- Evaluate original boards.
- Randomly permute letter identities while preserving Sudoku validity.
- Apply legal spatial transformations.
- Evaluate independently generated Sudoku boards without planted words.
- Compare models trained with and without symmetry augmentation.

**Success:** Quantify changes in branch accuracy, ranking consistency and solve rate across transformations. Report separately how much performance depends on the app generator.

**Risk:** The effect may be negligible. Demonstrating invariance would still strengthen the research.

This is an excellent interview topic because it shows awareness of unintended signals in real training data.

### 7. Learn a value function under tight budgets

The current model asks which legal letter belongs in a cell. The stronger research question is:

> Given this partial grid, how promising is the resulting search subtree?

Train a model to predict:

- Whether a partial state is solvable.
- Whether a bounded search will complete it.
- Expected remaining search effort.
- Whether a candidate leads to a contradiction several steps later.

Generate labels using classical search on training puzzles, including incorrect branches that the existing supervised examples underrepresent.

Use the model to order **depth-first search branches**, alongside beam search. The existing results give a compelling reason to experiment with backtracking as the host algorithm.

Compare against LCV, deterministic backtracking, shallow lookahead and stronger constraint propagation.

**Success:** More solves under matched wall-clock budgets, lower p95 expansion counts and consistent improvements across seeds and generators. I would target at least 10% less search work without increasing end-to-end latency before considering it a practical win.

**Risk:** Classical propagation may dominate again. A network executing thousands of tiny individual predictions can lose its advantage to inference overhead.

### 8. A common-state statistical benchmark

Current branch accuracies describe states reached by each solver. Different policies reach different states, making direct comparisons imperfect.

Construct a shared collection of genuine branching states. Include correct prefixes, incorrect prefixes and varying numbers of remaining candidates.

Evaluate every policy on exactly those states.

Measure top-one accuracy, reciprocal rank, calibration, contradiction detection and subsequent search cost. Bootstrap by puzzle, report paired confidence intervals and repeat training across seeds.

**Success:** A defensible answer to whether learned ranking improves decisions independently of the search trajectories it creates.

**Risk:** Too many metrics can obscure the central question. Declare one primary endpoint and treat the rest as diagnostics.

### 9. Harder variants

I would explore these only after the original 9×9 experiments are complete.

| Variant | Research value |
|---|---|
| Adversarially selected ordinary Sudoku | Tests difficult search while preserving the existing problem |
| Minimal-clue puzzles | Tests generalization beyond app distributions |
| Diagonal or Killer Sudoku | Tests additional constraint types |
| 16×16 puzzles | Tests scaling and computational cost |
| Shared 4×4, 6×6 and 9×9 model | Connects research to the app’s existing board sizes |

Start with deliberately search-intensive ordinary 9×9 puzzles. Select them using an independent difficulty criterion so the experiment does not disproportionately favor the learned policy.

**Success:** Scaling curves, transfer performance and an identifiable regime where learning improves over strong classical methods.

**Risk:** Scope expansion. A difficult dataset alone does not guarantee a useful ML contribution.

## The $9 RunPod experiment

I would spend the credit on the **learned value-function experiment**, after generating all labels locally.

RunPod’s [published GPU pricing](https://www.runpod.io/pricing) lists the RTX 4090 at $0.89/hour and RTX A5000 at $0.27/hour. Availability and the actual deployment quote can vary.

| GPU | VRAM | Planned hours | Compute cost |
|---|---:|---:|---:|
| **RTX 4090** | 24 GB | **8** | **$7.12** |
| RTX A5000 | 24 GB | 20 | $5.40 |

My preference is the 4090 for a short, bounded experiment.

| Time budget | Experiment |
|---|---|
| 0.5 h | Environment, throughput and overfitting checks |
| 1.5 h | Compact MLP value baseline |
| 3 h | Small recurrent constraint-graph network |
| 2 h | Repeat promising configurations across seeds |
| 1 h | Export, validation and contingency |

For the graph model, represent cells as nodes connected by Sudoku constraints. Use candidate masks, current assignments and repeated message passing to estimate downstream consequences. The [recurrent relational network literature](https://arxiv.org/abs/1711.08028) is a relevant starting point.

Prepare a few hundred thousand labeled partial states locally. Establish a useful CPU baseline before renting anything. The existing repository already contains graph, Transformer and reinforcement-learning experiments, so the worthwhile novelty is the learning objective.

At RunPod’s [published storage rates](https://docs.runpod.io/pods/pricing), 30 GB of running container storage for eight hours adds roughly $0.03. Target approximately **$7.15 total**, with a hard time limit and prompt termination after exporting results.

The training schedule is an estimate. Throughput has not been measured.

## The portfolio demo

### 10. Build a playable research story on Astro

I would give this project a dedicated page at a proposed `/projects/wordoku-ai` route on [joaquinalmora.pages.dev](https://joaquinalmora.pages.dev/).

The existing simulator already supports search replay and comparisons. The portfolio should give visitors something they can understand and participate in within 30 seconds.

**Opening headline**

> Can a neural network beat a classical Sudoku solver?
>
> I tested 16 solver configurations on 1,500 puzzles after building a word-Sudoku game downloaded by 500+ people. Backtracking won.

Then offer three short interactive experiences.

#### Pick the better hint

This is my favorite demo idea because I found an actual example in the research validation data.

On `research-20261214-21`, using the word CAMPFIRES, singles stall with 38 empty cells.

| Reveal | Additional cells solved through singles |
|---|---:|
| Row 1, column 1 → S | 0 |
| Row 1, column 2 → C | **37** |

Let visitors choose between the two cells. Animate the resulting deductions and explain why the choice mattered.

That is a memorable demonstration of the difference between a correct answer and a useful hint.

#### Race the solvers

Compare classical, heuristic and neural search on the same puzzle. Include a budget slider and show solved boards, failed branches, neural calls and search work.

Provide curated examples where each approach succeeds or struggles. Keep the overall benchmark visible so the examples have context.

#### Break the model

Let visitors permute letters or transform the puzzle and see how predictions change. This turns the generator-shortcut research into something tangible.

### Implementation approach

- Use a small Astro interactive component with precomputed traces.
- Lazy-load each puzzle and solver trace on demand.
- Include a browser-native deterministic solver for custom boards.
- Consider ONNX Runtime Web later if live neural inference adds enough value.
- Support keyboard navigation, reduced motion and narrow screens.
- Label recorded playback and actual browser execution clearly.

The current simulator data JavaScript file is approximately 1.58 MB before compression. Splitting traces would help keep the initial experience lightweight.

**Success:** A useful first interaction within ten seconds, smooth mobile interaction, accessible controls and a visitor who can explain the principal result after one minute.

**Risk:** Building a second full simulator. Reuse the existing replay data and focus the portfolio experience on a small number of compelling questions.

I could inspect the local simulator source, but the public portfolio was inaccessible through the available web and browser tools. The proposed integration is therefore independent of its current visual layout.

## Comparing against frontier LLMs

### 11. Run a small, controlled reasoning benchmark

This could be compelling portfolio content. I would keep it secondary to the main research.

Compare one current flagship model each from OpenAI, Anthropic and Google, recording exact model identifiers at execution time.

Use newly generated boards to reduce benchmark memorization concerns.

| Task | Suggested sample | Metric |
|---|---:|---|
| Solve a complete puzzle | 30 | Valid exact completions |
| Choose a legal branch | 100 | Correct first choice |
| Identify an invalid position | 50 | Precision and recall |
| Explain the next logical move | 50 | Verified correct explanations |
| Choose a useful hint | 50 | Subsequent logical progress |

Separate three conditions.

1. Text-only reasoning with a fixed output and reasoning budget.
2. Tool-assisted reasoning with access to explicitly documented deterministic tools.
3. The specialized Wordoku solver and hint engine.

Use identical puzzle encodings, fixed instructions, machine-validated outputs and a predefined retry policy. Record latency, token usage, cost, invalid outputs and unsupported explanations.

The particularly interesting result would be whether a general-purpose model can produce a good explanation for a move verified by a symbolic engine.

**Success:** A reproducible comparison of correctness, explanation quality, speed and cost. Include uncertainty intervals and examples of characteristic failures.

**Risk:** API costs, model drift, prompt sensitivity and unfair comparisons between tool-assisted and unaided systems. The GPU credit does not cover external model APIs. I would pilot this on ten puzzles before budgeting a larger study.

## How this reads to recruiters

The strongest story combines the shipped app, experimental rigor and a product decision.

| Audience | Lead with |
|---|---|
| New-grad SWE | Shipped application, deterministic generators, search algorithms, quality testing, interactive visualization |
| ML engineering | Dataset construction, leakage discovery, controlled ablations, distribution shift, bounded inference |
| Applied AI | Measurable hint usefulness, model deployment decisions, offline inference, user experience |
| Research-oriented roles | Negative results, shortcut analysis, generalization, paired statistical evaluation |

A strong interview summary using the currently available evidence would be:

> I built a neural solver using puzzles from my iOS game, which has over 500 downloads. After benchmarking 16 configurations on 1,500 fresh puzzles, I found that classical backtracking outperformed the neural solver. I then investigated where learning could improve the player experience and found that choosing the right hint could unlock an entire stalled puzzle.

I would keep the download figure attached to the shipped app, and distinguish future Core ML deployment from completed work.

## Evidence and limitations

- The fresh benchmark figures come from the other worker’s current [results](RESULTS.md) and [experiment log](experiments/clean/test.json). I inspected them without rerunning the one-shot benchmark.
- The hint and planted-word findings are my own read-only validation analyses. They need formal reproducibility tests before becoming publishable results.
- No human difficulty labels, physical-device latency measurements or frontier-model results were available.
- I could not independently verify the supplied download count or inspect the live portfolio.
- No files were edited, no work was delegated, no GPU credit was spent, and no external messages were sent.

## My top 5

1. **Optimal minimal-spoiler hints.** The validation evidence is unusually promising. Establish exact lookahead as the baseline for the future Core ML engine.
2. **Interactive Astro portfolio demo.** Make the 0-versus-37 deduction example the centerpiece. It gives recruiters an immediate reason to remember the project.
3. **Human-oriented difficulty prediction.** The strongest long-term opportunity for ML to improve the shipped product.
4. **Generator shortcut and symmetry study.** A distinctive, inexpensive research contribution grounded in a finding specific to Wordoku.
5. **Difficulty-controlled puzzle generation.** Close the loop between research, engineering and the experience of playing the game.

I would treat the $7 GPU experiment as a bounded research extension after the first four. The project already has a compelling result. Its biggest opportunity now is showing how that result changed what you chose to build.
