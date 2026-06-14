"""Mine supervised examples from model-missed solve states."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from typing import Any

from wordoku_ai.data import load_jsonl, validate_record
from wordoku_ai.solve_eval import (
    ValuePredictor,
    legal_candidates_for_puzzle,
    load_torch_predictor,
)


def mine_failure_examples(
    records: list[dict[str, Any]],
    predictor: ValuePredictor,
    *,
    max_steps: int = 81,
    max_examples_per_record: int | None = None,
) -> list[dict[str, Any]]:
    """Return labeled examples for states where the predictor's top choice misses.

    The replay follows the correct solution path after mining each missed state.
    This avoids training on test-time wrong branches while still exposing the
    model to intermediate solve states where its ranking was weak.
    """
    examples: list[dict[str, Any]] = []
    for record in records:
        errors = validate_record(record)
        if errors:
            raise ValueError("Invalid record: " + "; ".join(errors))

        puzzle = [-1 if value is None else value for value in record["puzzle"]["cells"]]
        solution = record["solution"]["cells"]
        mined_for_record = 0

        for step in range(1, max_steps + 1):
            blank_indices = [index for index, value in enumerate(puzzle) if value == -1]
            if not blank_indices:
                break

            selectable = {
                index: candidates
                for index in blank_indices
                if (candidates := legal_candidates_for_puzzle(puzzle, index))
            }
            if not selectable:
                break

            cell_index = min(selectable, key=lambda index: (len(selectable[index]), index))
            ranking = _rank_values(predictor, record, puzzle, cell_index)
            true_value = solution[cell_index]
            top_prediction = ranking[0][0] if ranking else None
            top_probability = ranking[0][1] if ranking else 0.0

            if top_prediction != true_value:
                examples.append(
                    _example_from_state(
                        record,
                        puzzle,
                        cell_index=cell_index,
                        label=true_value,
                        step=step,
                        top_prediction=top_prediction,
                        top_probability=top_probability,
                        candidate_count=len(selectable[cell_index]),
                    )
                )
                mined_for_record += 1
                if max_examples_per_record is not None and mined_for_record >= max_examples_per_record:
                    break

            puzzle[cell_index] = true_value

    return examples


def write_failure_examples(
    records: list[dict[str, Any]],
    predictor: ValuePredictor,
    output_path: str | Path,
    *,
    failure_report_path: str | Path | None = None,
    max_steps: int = 81,
    max_examples_per_record: int | None = None,
) -> dict[str, Any]:
    """Mine examples and write them as JSONL."""
    output_path = Path(output_path)
    selected_records = _filter_failed_records(records, failure_report_path)
    examples = mine_failure_examples(
        selected_records,
        predictor,
        max_steps=max_steps,
        max_examples_per_record=max_examples_per_record,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, separators=(",", ":")) + "\n")

    return {
        "output_path": str(output_path),
        "failure_report_path": str(failure_report_path) if failure_report_path is not None else None,
        "record_count": len(selected_records),
        "example_count": len(examples),
        "max_steps": max_steps,
        "max_examples_per_record": max_examples_per_record,
    }


def write_augmented_splits(
    splits_dir: str | Path,
    mined_examples_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Append mined examples to train.jsonl and copy val/test unchanged."""
    splits_dir = Path(splits_dir)
    mined_examples_path = Path(mined_examples_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_lines = _read_jsonl_lines(splits_dir / "train.jsonl")
    mined_lines = _read_jsonl_lines(mined_examples_path)
    (output_dir / "train.jsonl").write_text(
        "\n".join(train_lines + mined_lines) + ("\n" if train_lines or mined_lines else ""),
        encoding="utf-8",
    )
    shutil.copyfile(splits_dir / "val.jsonl", output_dir / "val.jsonl")
    shutil.copyfile(splits_dir / "test.jsonl", output_dir / "test.jsonl")

    return {
        "splits_dir": str(splits_dir),
        "mined_examples_path": str(mined_examples_path),
        "output_dir": str(output_dir),
        "train_original_count": len(train_lines),
        "mined_count": len(mined_lines),
        "train_augmented_count": len(train_lines) + len(mined_lines),
    }


def _example_from_state(
    record: dict[str, Any],
    puzzle: list[int],
    *,
    cell_index: int,
    label: int,
    step: int,
    top_prediction: int | None,
    top_probability: float,
    candidate_count: int,
) -> dict[str, Any]:
    return {
        "puzzle_id": f"{record['id']}:failure:{step}:{cell_index}",
        "source_puzzle_id": record["id"],
        "word": record["word"],
        "difficulty": record["difficulty"],
        "cell_index": cell_index,
        "puzzle": puzzle.copy(),
        "givens_mask": record["puzzle"]["givensMask"],
        "label": label,
        "mined": {
            "source": "failure_state",
            "step": step,
            "top_prediction": top_prediction,
            "top_probability": top_probability,
            "candidate_count": candidate_count,
        },
    }


def _filter_failed_records(
    records: list[dict[str, Any]],
    failure_report_path: str | Path | None,
) -> list[dict[str, Any]]:
    if failure_report_path is None:
        return records

    report = json.loads(Path(failure_report_path).read_text(encoding="utf-8"))
    failed_ids = {
        result["id"]
        for result in report.get("records", [])
        if not result.get("solved", False)
    }
    return [record for record in records if record.get("id") in failed_ids]


def _rank_values(
    predictor: ValuePredictor,
    record: dict[str, Any],
    puzzle: list[int],
    cell_index: int,
) -> list[tuple[int, float]]:
    ranker = getattr(predictor, "rank_values", None)
    if callable(ranker):
        return ranker(record, puzzle, cell_index)

    predictions = predictor.predict_values(record, puzzle, [cell_index])
    predicted_value = predictions.get(cell_index)
    return [(predicted_value, 1.0)] if isinstance(predicted_value, int) else []


def _read_jsonl_lines(path: Path) -> list[str]:
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine training examples from model-missed solve states."
    )
    parser.add_argument("raw_path", help="Path to raw Wordoku JSONL records")
    parser.add_argument("--model-path", required=True, help="Path to a supported torch checkpoint")
    parser.add_argument("--output-path", required=True, help="Path to write mined examples JSONL")
    parser.add_argument(
        "--failure-report-path",
        default=None,
        help="Optional solve report; only unsolved records are mined",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=81)
    parser.add_argument("--max-examples-per-record", type=int, default=None)
    parser.add_argument("--augment-splits-dir", default=None)
    parser.add_argument("--augmented-output-dir", default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    args = parser.parse_args(argv)

    try:
        if importlib.util.find_spec("torch") is None:
            raise ModuleNotFoundError(
                "PyTorch is not installed. Install with `python3 -m pip install -e '.[torch]'`."
            )
        records = list(load_jsonl(args.raw_path))
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("limit must be at least 1")
            records = records[: args.limit]

        predictor = load_torch_predictor(args.model_path, device_name=args.device)
        summary = write_failure_examples(
            records,
            predictor,
            args.output_path,
            failure_report_path=args.failure_report_path,
            max_steps=args.max_steps,
            max_examples_per_record=args.max_examples_per_record,
        )
        if args.augment_splits_dir or args.augmented_output_dir:
            if not args.augment_splits_dir or not args.augmented_output_dir:
                raise ValueError("augment-splits-dir and augmented-output-dir must be provided together")
            summary["augmented_splits"] = write_augmented_splits(
                args.augment_splits_dir,
                args.output_path,
                args.augmented_output_dir,
            )
    except (OSError, ValueError, ModuleNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
