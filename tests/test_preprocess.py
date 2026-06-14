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
