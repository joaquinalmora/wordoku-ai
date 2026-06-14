import json

import pytest

from wordoku_ai.preprocess import preprocess_jsonl
from wordoku_ai.split import main, split_examples_by_puzzle_id, write_splits


def _load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_split_examples_by_puzzle_id_has_no_id_leakage(tmp_path) -> None:
    examples_path = tmp_path / "examples.jsonl"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    examples = _load_jsonl(examples_path)

    splits = split_examples_by_puzzle_id(examples, seed=7)

    ids_by_split = {
        split_name: {example["puzzle_id"] for example in split_examples}
        for split_name, split_examples in splits.items()
    }
    assert set(splits) == {"train", "val", "test"}
    assert len(ids_by_split["train"]) == 2
    assert len(ids_by_split["val"]) == 1
    assert len(ids_by_split["test"]) == 1
    assert ids_by_split["train"].isdisjoint(ids_by_split["val"])
    assert ids_by_split["train"].isdisjoint(ids_by_split["test"])
    assert ids_by_split["val"].isdisjoint(ids_by_split["test"])
    assert sum(len(split_examples) for split_examples in splits.values()) == 180


def test_split_examples_by_puzzle_id_is_deterministic(tmp_path) -> None:
    examples_path = tmp_path / "examples.jsonl"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    examples = _load_jsonl(examples_path)

    first = split_examples_by_puzzle_id(examples, seed=11)
    second = split_examples_by_puzzle_id(examples, seed=11)

    assert first == second


def test_split_examples_by_puzzle_id_rejects_missing_puzzle_id() -> None:
    with pytest.raises(ValueError, match="example 1 missing string puzzle_id"):
        split_examples_by_puzzle_id([{"cell_index": 1, "label": 1}])


def test_write_splits_creates_jsonl_files_and_summary(tmp_path) -> None:
    examples_path = tmp_path / "examples.jsonl"
    output_dir = tmp_path / "splits"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)

    summary = write_splits(examples_path, output_dir, seed=7)

    assert summary["input_path"] == str(examples_path)
    assert summary["output_dir"] == str(output_dir)
    assert summary["seed"] == 7
    assert summary["record_counts"] == {"train": 2, "val": 1, "test": 1}
    assert sum(summary["example_counts"].values()) == 180
    assert (output_dir / "train.jsonl").exists()
    assert (output_dir / "val.jsonl").exists()
    assert (output_dir / "test.jsonl").exists()


def test_main_writes_splits_and_prints_summary(tmp_path, capsys) -> None:
    examples_path = tmp_path / "examples.jsonl"
    output_dir = tmp_path / "splits"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)

    exit_code = main([str(examples_path), str(output_dir), "--seed", "7"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out)["example_counts"]
    assert (output_dir / "train.jsonl").exists()
