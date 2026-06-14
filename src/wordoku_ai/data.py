"""Dataset loading and validation utilities for Wordoku JSONL exports.

The production iOS app owns puzzle generation and solving. This module is only
research-side scaffolding for exported records; it does not contain app engine
code or any neural-model dependencies.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import json
from pathlib import Path
import sys
from typing import Any, Iterator


BOARD_SIZE = 81
VALID_VALUES = set(range(9))
REQUIRED_TOP_LEVEL_FIELDS = {
    "schemaVersion",
    "id",
    "word",
    "difficulty",
    "generation",
    "puzzle",
    "solution",
    "validation",
}


def load_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield records from a JSONL file, ignoring blank lines."""
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                msg = f"Invalid JSON on line {line_number}: {error.msg}"
                raise ValueError(msg) from error
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object")
            yield record


def validate_record(record: dict[str, Any]) -> list[str]:
    """Return validation errors for one record, or an empty list if valid."""
    errors: list[str] = []

    missing = sorted(REQUIRED_TOP_LEVEL_FIELDS - set(record))
    if missing:
        errors.append(f"missing top-level fields: {', '.join(missing)}")

    puzzle = record.get("puzzle")
    solution = record.get("solution")
    if not isinstance(puzzle, dict):
        errors.append("puzzle must be an object")
        puzzle = {}
    if not isinstance(solution, dict):
        errors.append("solution must be an object")
        solution = {}

    puzzle_cells = puzzle.get("cells")
    solution_cells = solution.get("cells")
    givens_mask = puzzle.get("givensMask")
    given_count = puzzle.get("givenCount")

    _validate_sequence_length(errors, "puzzle.cells", puzzle_cells)
    _validate_sequence_length(errors, "solution.cells", solution_cells)
    _validate_sequence_length(errors, "puzzle.givensMask", givens_mask)

    if isinstance(puzzle_cells, list):
        for index, value in enumerate(puzzle_cells):
            if value is not None and not _is_zero_based_value(value):
                errors.append(f"puzzle.cells[{index}] must be null or 0...8")

    if isinstance(solution_cells, list):
        for index, value in enumerate(solution_cells):
            if not _is_zero_based_value(value):
                errors.append(f"solution.cells[{index}] must be 0...8")

    if isinstance(givens_mask, list):
        for index, value in enumerate(givens_mask):
            if not _is_mask_value(value):
                errors.append(f"puzzle.givensMask[{index}] must be 0 or 1")

    if not isinstance(given_count, int) or isinstance(given_count, bool):
        errors.append("puzzle.givenCount must be an integer")
    elif isinstance(givens_mask, list) and all(_is_mask_value(value) for value in givens_mask):
        mask_sum = sum(givens_mask)
        if given_count != mask_sum:
            errors.append(f"puzzle.givenCount {given_count} does not match mask sum {mask_sum}")

    if (
        isinstance(puzzle_cells, list)
        and len(puzzle_cells) == BOARD_SIZE
        and isinstance(solution_cells, list)
        and len(solution_cells) == BOARD_SIZE
        and isinstance(givens_mask, list)
        and len(givens_mask) == BOARD_SIZE
    ):
        for index, mask_value in enumerate(givens_mask):
            puzzle_value = puzzle_cells[index]
            solution_value = solution_cells[index]
            if mask_value == 1:
                if puzzle_value is None:
                    errors.append(f"puzzle.cells[{index}] is null but mask marks a given")
                elif puzzle_value != solution_value:
                    errors.append(
                        f"puzzle.cells[{index}]={puzzle_value} does not match "
                        f"solution.cells[{index}]={solution_value}"
                    )
            elif mask_value == 0 and puzzle_value is not None:
                errors.append(f"puzzle.cells[{index}] has a value but mask marks a blank")

    return errors


def validate_dataset(records: Iterable[dict[str, Any]]) -> list[str]:
    """Return dataset-level validation errors for all records."""
    errors: list[str] = []
    seen_ids: set[str] = set()

    for index, record in enumerate(records, start=1):
        record_id = record.get("id", f"record-{index}")
        prefix = f"record {index} ({record_id})"
        for error in validate_record(record):
            errors.append(f"{prefix}: {error}")

        if isinstance(record_id, str):
            if record_id in seen_ids:
                errors.append(f"{prefix}: duplicate id")
            seen_ids.add(record_id)

    return errors


def board_to_tensor_like(record: dict[str, Any]) -> dict[str, list[list[int]]]:
    """Convert a valid record into nested lists that resemble tensor inputs.

    Blanks are encoded as ``-1`` in the puzzle grid. Values remain zero-based
    integers ``0...8`` so future ML code can choose its own encoding later.
    """
    errors = validate_record(record)
    if errors:
        raise ValueError("Invalid record: " + "; ".join(errors))

    puzzle_cells = record["puzzle"]["cells"]
    givens_mask = record["puzzle"]["givensMask"]
    solution_cells = record["solution"]["cells"]

    return {
        "puzzle": _chunks([-1 if value is None else value for value in puzzle_cells]),
        "givens_mask": _chunks(givens_mask),
        "solution": _chunks(solution_cells),
    }


def _validate_sequence_length(errors: list[str], name: str, value: Any) -> None:
    if not isinstance(value, list):
        errors.append(f"{name} must be a list")
    elif len(value) != BOARD_SIZE:
        errors.append(f"{name} length must be {BOARD_SIZE}, got {len(value)}")


def _is_zero_based_value(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value in VALID_VALUES


def _is_mask_value(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value in {0, 1}


def _chunks(values: list[int]) -> list[list[int]]:
    return [values[index : index + 9] for index in range(0, BOARD_SIZE, 9)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a Wordoku JSONL dataset.")
    parser.add_argument("path", help="Path to a JSONL file of Wordoku puzzle records")
    args = parser.parse_args(argv)

    try:
        records = list(load_jsonl(args.path))
        errors = validate_dataset(records)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    summary = {
        "path": args.path,
        "record_count": len(records),
        "valid": not errors,
        "error_count": len(errors),
        "errors": errors,
    }
    print(json.dumps(summary, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
