"""Run from the repo root with python -m experiments.trm_wordoku_01.compare_pruned."""

import torch

from experiments.pruned import compare_solvers as harness
from wordoku_ai.retrain import artifact, verified, write_once
from wordoku_ai.trm_benchmark import checked_receipt, decision
from wordoku_ai.trm_data import RUN
from wordoku_ai.trm_model import predict
from wordoku_ai.trm_train import load_ema


def solve(model, board, depth):
    puzzles = torch.tensor([[int(c) + 1 for c in board.replace(".", "0")]])
    tokens = predict(model, puzzles, [depth])[depth][0]
    return "".join("." if token <= 1 else str(token - 1) for token in tokens.tolist())


def main():
    selection = checked_receipt(RUN, "selection")
    if {k: v for k, v in selection.items() if k != "created"} != decision(RUN):
        raise ValueError("frozen selection changed")
    frozen = selection["scratch"]
    protocol = selection["protocol"]
    model = load_ema(verified(frozen["file"]), protocol["inputs"], frozen["step"])
    boards, keys, benchmark, _ = harness.read_benchmark()
    runs = harness.timed(lambda board: solve(model, board, frozen["depth"]), boards)
    result = harness.score(runs, keys)
    write_once(
        RUN / "pruned.json",
        dict(
            selection=artifact(RUN / "selection.json"),
            benchmark=benchmark,
            harness=artifact("experiments/pruned/compare_solvers.py"),
            adapter=artifact(RUN / "compare_pruned.py"),
            environment=protocol["environment"],
            puzzles=len(keys),
            depth=frozen["depth"],
            **result,
        ),
    )


if __name__ == "__main__":
    main()
