# Résumé entry — Wordoku

One combined project entry: a shipped iOS/macOS game plus the ML research built
on top of it. Fill in the `[bracketed]` App Store metrics with real numbers (or
delete clauses that don't apply — don't claim metrics you can't back up).

---

**Wordoku** — *SwiftUI iOS/macOS game + ML research project*
Swift, SwiftUI, Python, PyTorch

- **Designed, built, and shipped Wordoku**, a word-Sudoku game for iOS & macOS in
  SwiftUI (daily challenges with archive, hint engine, interactive tutorial, full
  accessibility support); released on the App Store `[Mon 20XX]` with a `[4.X]★`/5
  rating across `[N]` reviews and `[N]K+` downloads.
- **Built Wordoku AI, a neuro-symbolic ML pipeline that solves the puzzles** — a
  neural per-cell policy guiding constraint-pruned beam search reaches a **99.5%
  solve rate on 1,500 held-out puzzles** (from a ~60%-accurate per-cell model);
  ran controlled ablations and a four-architecture bake-off (MLP/CNN/GNN/
  Transformer) plus REINFORCE fine-tuning, with 121 automated tests and fully
  reproducible results.

---

## Variants

**Shorter ML bullet** (tight on space):

- Built a neuro-symbolic Wordoku solver (neural policy + constraint-pruned beam
  search) hitting 99.5% on 1,500 held-out puzzles; benchmarked four architectures
  and RL fine-tuning, 121 tests, fully reproducible.

**If the app is not yet on the App Store**, replace the store clause with one of:

- "…released to TestFlight beta `[Mon 20XX]`."
- Lead with the feature set and cross-platform SwiftUI work and drop store metrics
  entirely until they exist.

## Notes / fill-ins

- `[Mon 20XX]` — App Store (or TestFlight) release date.
- `[4.X]★` / `[N]` reviews / `[N]K+` downloads — real App Store Connect numbers.
- Supporting links for a portfolio: [`RESULTS.md`](RESULTS.md) (technical writeup),
  the App Store listing, and the public repo once pushed.
