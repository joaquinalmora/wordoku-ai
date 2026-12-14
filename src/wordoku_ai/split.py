"""Split supervised Wordoku examples without puzzle-id leakage."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys
from typing import Any


SplitName = str
Example = dict[str, Any]


def source_id(example: Example) -> str:
    parent = example.get("source_puzzle_id", example.get("puzzle_id"))
    if not isinstance(parent, str) or not parent:
        raise ValueError("missing source puzzle_id")
    return parent


def split_ids(directory, names=("train", "val")):
    """Check parent membership without materializing the example arrays."""
    memberships = {}
    seen = set()
    for name in names:
        with (Path(directory) / f"{name}.jsonl").open() as rows:
            ids = set()
            originals = set()
            for line in rows:
                if not line.strip():
                    continue
                row = json.loads(line)
                parent = source_id(row)
                ids.add(parent)
                if row["puzzle_id"] == parent:
                    originals.add(parent)
            if name == "train" and ids - originals:
                raise ValueError("possible source overlap: mined parent missing from training")
        if seen & ids:
            raise ValueError(f"source puzzle overlap in {name}")
        seen.update(ids)
        memberships[name] = ids
    return memberships


def training_ids(directory):
    names = ["train", "val"]
    if (Path(directory) / "test.jsonl").exists():
        names.append("test")
    return split_ids(directory, names)["train"]


def load_examples(path: str | Path) -> list[Example]:
    """Load supervised JSONL examples from disk."""
    examples: list[Example] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as error:
                msg = f"Invalid JSON on line {line_number}: {error.msg}"
                raise ValueError(msg) from error
            if not isinstance(example, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object")
            examples.append(example)
    return examples


def split_examples_by_puzzle_id(
    examples: list[Example],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 0,
) -> dict[SplitName, list[Example]]:
    """Split examples by puzzle id so no puzzle appears in multiple splits."""
    _validate_ratios(train_ratio, val_ratio, test_ratio)

    grouped: dict[str, list[Example]] = {}
    for index, example in enumerate(examples, start=1):
        puzzle_id = example.get("puzzle_id")
        if not isinstance(puzzle_id, str) or not puzzle_id:
            raise ValueError(f"example {index} missing string puzzle_id")
        grouped.setdefault(source_id(example), []).append(example)

    puzzle_ids = sorted(grouped)
    random.Random(seed).shuffle(puzzle_ids)
    train_ids, val_ids, test_ids = _split_ids(
        puzzle_ids,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    ids_by_split = {
        "train": set(train_ids),
        "val": set(val_ids),
        "test": set(test_ids),
    }
    return {
        split_name: [
            example
            for puzzle_id in puzzle_ids
            if puzzle_id in split_ids
            for example in grouped[puzzle_id]
        ]
        for split_name, split_ids in ids_by_split.items()
    }


def write_splits(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 0,
) -> dict[str, Any]:
    """Write train/val/test JSONL files and return a split summary."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    examples = load_examples(input_path)
    splits = split_examples_by_puzzle_id(
        examples,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    for split_name, split_examples in splits.items():
        split_path = output_dir / f"{split_name}.jsonl"
        with split_path.open("w", encoding="utf-8") as handle:
            for example in split_examples:
                handle.write(json.dumps(example, separators=(",", ":")) + "\n")

    return {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        "record_counts": {
            split_name: len({source_id(example) for example in split_examples})
            for split_name, split_examples in splits.items()
        },
        "example_counts": {
            split_name: len(split_examples) for split_name, split_examples in splits.items()
        },
    }


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(ratio < 0 for ratio in ratios):
        raise ValueError("split ratios must be non-negative")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1.0")


def _split_ids(
    puzzle_ids: list[str],
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[list[str], list[str], list[str]]:
    count = len(puzzle_ids)
    if count == 0:
        return [], [], []
    if count == 1:
        return puzzle_ids, [], []
    if count == 2:
        return puzzle_ids[:1], [], puzzle_ids[1:]

    test_count = max(1 if test_ratio > 0 else 0, round(count * test_ratio))
    val_count = max(1 if val_ratio > 0 else 0, round(count * val_ratio))
    if test_count + val_count >= count:
        val_count = max(0, count - test_count - 1)

    train_count = count - val_count - test_count
    train_ids = puzzle_ids[:train_count]
    val_ids = puzzle_ids[train_count : train_count + val_count]
    test_ids = puzzle_ids[train_count + val_count :]
    return train_ids, val_ids, test_ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split supervised Wordoku examples by puzzle id.")
    parser.add_argument("input_path", help="Path to supervised examples JSONL")
    parser.add_argument("output_dir", help="Directory for train/val/test JSONL files")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        summary = write_splits(
            args.input_path,
            args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
