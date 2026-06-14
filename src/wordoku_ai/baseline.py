"""Simple non-neural baselines for Wordoku ML experiments.

The deterministic Wordoku solver in the production app remains the 100%
correctness baseline. The baselines here operate only on exported datasets and
provide quick sanity checks before any model training exists.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable, Sequence
from typing import Any

from wordoku_ai.data import VALID_VALUES, load_jsonl, validate_dataset, validate_record


Move = dict[str, int]


def deterministic_solver_baseline_note() -> str:
    """Return a short description of the intended baseline comparison."""
    return "Compare ML predictions against the production deterministic solver."


def random_blank_cell_baseline(record: dict[str, Any]) -> Move | None:
    """Choose a random blank cell and a random zero-based value ``0...8``."""
    _raise_if_invalid(record)
    blanks = _blank_indices(record)
    if not blanks:
        return None
    return {"cell_index": random.choice(blanks), "value": random.randrange(9)}


def random_legal_candidate_baseline(record: dict[str, Any]) -> Move | None:
    """Choose a random blank cell with legal row/column/box candidates."""
    _raise_if_invalid(record)
    candidates_by_cell = {
        index: candidates
        for index in _blank_indices(record)
        if (candidates := legal_candidates(record, index))
    }
    if not candidates_by_cell:
        return None

    cell_index = random.choice(list(candidates_by_cell))
    return {"cell_index": cell_index, "value": random.choice(sorted(candidates_by_cell[cell_index]))}


def evaluate_baseline(
    records: Sequence[dict[str, Any]],
    baseline_fn: Callable[[dict[str, Any]], Move | None],
    trials: int = 100,
) -> dict[str, float | int | str]:
    """Evaluate a move-prediction baseline across records and repeated trials.

    Metrics are computed against the selected move:

    - ``cell_accuracy``: predicted cell is a blank puzzle cell.
    - ``value_accuracy``: predicted value matches the solution at that cell.
    - ``exact_move_accuracy``: both the cell and value are correct.
    - ``invalid_move_rate``: missing, out-of-range, given-cell, or illegal move.
    """
    if trials < 1:
        raise ValueError("trials must be at least 1")

    dataset_errors = validate_dataset(records)
    if dataset_errors:
        raise ValueError("Invalid dataset: " + "; ".join(dataset_errors))

    total = len(records) * trials
    if total == 0:
        return {
            "baseline": baseline_fn.__name__,
            "record_count": 0,
            "trials_per_record": trials,
            "total_predictions": 0,
            "cell_accuracy": 0.0,
            "value_accuracy": 0.0,
            "exact_move_accuracy": 0.0,
            "invalid_move_rate": 0.0,
        }

    correct_cells = 0
    correct_values = 0
    exact_moves = 0
    invalid_moves = 0

    for record in records:
        for _ in range(trials):
            move = baseline_fn(record)
            if move is None or not _move_has_expected_shape(move):
                invalid_moves += 1
                continue

            cell_index = move["cell_index"]
            value = move["value"]
            cell_is_blank = cell_index in _blank_indices(record)
            value_matches_solution = _value_matches_solution(record, cell_index, value)
            move_is_legal = cell_is_blank and value in legal_candidates(record, cell_index)

            if cell_is_blank:
                correct_cells += 1
            if value_matches_solution:
                correct_values += 1
            if cell_is_blank and value_matches_solution:
                exact_moves += 1
            if not move_is_legal:
                invalid_moves += 1

    return {
        "baseline": baseline_fn.__name__,
        "record_count": len(records),
        "trials_per_record": trials,
        "total_predictions": total,
        "cell_accuracy": correct_cells / total,
        "value_accuracy": correct_values / total,
        "exact_move_accuracy": exact_moves / total,
        "invalid_move_rate": invalid_moves / total,
    }


def legal_candidates(record: dict[str, Any], cell_index: int) -> set[int]:
    """Return values allowed by row, column, and 3x3 box constraints."""
    puzzle_cells = record["puzzle"]["cells"]
    if cell_index < 0 or cell_index >= 81 or puzzle_cells[cell_index] is not None:
        return set()

    row = cell_index // 9
    col = cell_index % 9
    box_row = (row // 3) * 3
    box_col = (col // 3) * 3

    used = set()
    used.update(value for value in puzzle_cells[row * 9 : row * 9 + 9] if value is not None)
    used.update(puzzle_cells[r * 9 + col] for r in range(9) if puzzle_cells[r * 9 + col] is not None)
    used.update(
        puzzle_cells[r * 9 + c]
        for r in range(box_row, box_row + 3)
        for c in range(box_col, box_col + 3)
        if puzzle_cells[r * 9 + c] is not None
    )
    return VALID_VALUES - used


def _raise_if_invalid(record: dict[str, Any]) -> None:
    errors = validate_record(record)
    if errors:
        raise ValueError("Invalid record: " + "; ".join(errors))


def _blank_indices(record: dict[str, Any]) -> list[int]:
    return [index for index, value in enumerate(record["puzzle"]["cells"]) if value is None]


def _move_has_expected_shape(move: Move) -> bool:
    return (
        set(move) == {"cell_index", "value"}
        and isinstance(move["cell_index"], int)
        and isinstance(move["value"], int)
        and not isinstance(move["cell_index"], bool)
        and not isinstance(move["value"], bool)
        and 0 <= move["cell_index"] < 81
        and move["value"] in VALID_VALUES
    )


def _value_matches_solution(record: dict[str, Any], cell_index: int, value: int) -> bool:
    return 0 <= cell_index < 81 and record["solution"]["cells"][cell_index] == value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run simple Wordoku baselines.")
    parser.add_argument("path", help="Path to a JSONL file of Wordoku puzzle records")
    parser.add_argument("--trials", type=int, default=100, help="Trials per record; default: 100")
    args = parser.parse_args(argv)

    try:
        records = list(load_jsonl(args.path))
        results = [
            evaluate_baseline(records, random_blank_cell_baseline, trials=args.trials),
            evaluate_baseline(records, random_legal_candidate_baseline, trials=args.trials),
        ]
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps({"path": args.path, "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
