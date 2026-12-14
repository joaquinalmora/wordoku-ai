# Wordoku AI

Built a Python and PyTorch solver for 9×9 Wordoku with neural letter ranking, minimum-remaining-values cell selection and beam search that removes contradictions before selecting the top boards.

- Compared 23 solver configurations on 1,500 newly generated puzzles after selecting the model on a separate 500-puzzle validation set. Deterministic backtracking solved 1,500, adaptive least-constraining-value search solved 1,490 and adaptive neural search solved 1,489.
- Removed validation leakage from error mining and measured ranking accuracy at genuine choices. Skipping forced moves avoided inference on 89.44% of adaptive neural expansions.
- Built a side-by-side replay of search decisions and packaged a runnable checkpoint, example boards and hash-verified experiment logs.

[Methods and results](RESULTS.md) · [Demo](README.md#try-the-solver)
