import json

import pytest

from wordoku_ai.data import load_jsonl
from wordoku_ai.preprocess import examples_from_record, main, preprocess_jsonl


def test_examples_from_record_creates_one_example_per_blank_cell() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    examples = list(examples_from_record(record))

    assert len(examples) == 48
    assert examples[0] == {
        "puzzle_id": "sample-001",
        "word": "CAMPFIRES",
        "difficulty": "easy",
        "cell_index": 1,
        "puzzle": [0, -1, -1, 3, -1, -1, 6, -1, -1]
        + [-1, 4, 5, -1, -1, 8, -1, -1, 2]
        + [-1, 7, 8, -1, 1, -1, -1, 4, -1]
        + [1, -1, -1, 4, -1, -1, 7, -1, -1]
        + [-1, -1, 6, -1, 8, 0, -1, -1, 3]
        + [-1, 8, -1, -1, 2, 3, -1, 5, -1]
        + [2, -1, -1, 5, -1, -1, 8, -1, -1]
        + [-1, -1, 7, -1, -1, 1, -1, 3, 4]
        + [-1, 0, -1, -1, 3, -1, -1, 6, 7],
        "givens_mask": record["puzzle"]["givensMask"],
        "label": 1,
    }


def test_examples_from_record_rejects_invalid_record() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))
    record["puzzle"]["cells"][0] = None

    with pytest.raises(ValueError, match="mask marks a given"):
        list(examples_from_record(record))


def test_examples_from_record_accepts_flat_production_export_schema() -> None:
    record = {
        "schemaVersion": "wordoku-production-dataset-v1",
        "id": "production-smoke-en-easy-0001",
        "source": "wordoku-ios-production-exporter",
        "language": "en",
        "locale": "en_US",
        "difficulty": "easy",
        "word": "CAMPFIRES",
        "displayWord": "CAMPFIRES",
        "alphabet": list("CAMPFIRES"),
        "puzzleCells": [0, None, -1, 3] + [None] * 77,
        "puzzleLetters": [],
        "givens": [True, False, False, True] + [False] * 77,
        "solutionCells": [0, 1, 2, 3] + [4] * 77,
        "solutionLetters": [],
        "metadata": {"targetGivens": 34},
        "validation": {"valid": True, "uniqueSolution": True},
    }

    examples = list(examples_from_record(record))

    assert len(examples) == 79
    assert examples[0]["puzzle_id"] == "production-smoke-en-easy-0001"
    assert examples[0]["cell_index"] == 1
    assert examples[0]["puzzle"][:4] == [0, -1, -1, 3]
    assert examples[0]["givens_mask"][:4] == [1, 0, 0, 1]
    assert examples[0]["label"] == 1


def test_preprocess_jsonl_writes_flat_jsonl_examples(tmp_path) -> None:
    output_path = tmp_path / "processed" / "sample_examples.jsonl"

    summary = preprocess_jsonl("data/raw/sample_levels.jsonl", output_path)

    lines = output_path.read_text(encoding="utf-8").splitlines()
    first_example = json.loads(lines[0])
    assert summary == {
        "input_path": "data/raw/sample_levels.jsonl",
        "output_path": str(output_path),
        "record_count": 4,
        "example_count": 180,
    }
    assert len(lines) == 180
    assert first_example["puzzle_id"] == "sample-001"
    assert first_example["cell_index"] == 1
    assert first_example["label"] == 1


def test_main_writes_examples_and_prints_summary(tmp_path, capsys) -> None:
    output_path = tmp_path / "sample_examples.jsonl"

    exit_code = main(["data/raw/sample_levels.jsonl", str(output_path)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out) == {
        "input_path": "data/raw/sample_levels.jsonl",
        "output_path": str(output_path),
        "record_count": 4,
        "example_count": 180,
    }
    assert output_path.exists()
