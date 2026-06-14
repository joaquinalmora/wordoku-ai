"""Preprocess valid Wordoku exports into supervised training examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Iterator

from wordoku_ai.data import load_jsonl, normalize_record, validate_record


Example = dict[str, str | int | list[int]]


def examples_from_record(record: dict[str, Any]) -> Iterator[Example]:
    """Yield one supervised value-prediction example for each blank cell."""
    errors = validate_record(record)
    if errors:
        raise ValueError("Invalid record: " + "; ".join(errors))
    record = normalize_record(record)

    puzzle_cells = record["puzzle"]["cells"]
    solution_cells = record["solution"]["cells"]
    puzzle = [-1 if value is None else value for value in puzzle_cells]
    givens_mask = record["puzzle"]["givensMask"]

    for cell_index, value in enumerate(puzzle_cells):
        if value is None:
            yield {
                "puzzle_id": record["id"],
                "word": record["word"],
                "difficulty": record["difficulty"],
                "cell_index": cell_index,
                "puzzle": puzzle,
                "givens_mask": givens_mask,
                "label": solution_cells[cell_index],
            }


def preprocess_jsonl(input_path: str | Path, output_path: str | Path) -> dict[str, int | str]:
    """Write flat JSONL supervised examples from raw Wordoku JSONL records."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    record_count = 0
    example_count = 0

    with output_path.open("w", encoding="utf-8") as handle:
        for record in load_jsonl(input_path):
            record_count += 1
            for example in examples_from_record(record):
                handle.write(json.dumps(example, separators=(",", ":")) + "\n")
                example_count += 1

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "record_count": record_count,
        "example_count": example_count,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preprocess Wordoku JSONL exports into supervised JSONL examples."
    )
    parser.add_argument("input_path", help="Path to a raw Wordoku JSONL file")
    parser.add_argument("output_path", help="Path to write supervised JSONL examples")
    args = parser.parse_args(argv)

    try:
        summary = preprocess_jsonl(args.input_path, args.output_path)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
