import importlib.util
import json

import pytest

from wordoku_ai.data import load_jsonl
from wordoku_ai.mine_failures import (
    mine_failure_examples,
    main,
    write_augmented_splits,
    write_failure_examples,
)
from wordoku_ai.preprocess import preprocess_jsonl
from wordoku_ai.solve_eval import legal_candidates_for_puzzle
from wordoku_ai.split import write_splits


class OraclePredictor:
    def predict_values(self, record: dict, puzzle: list[int], cell_indices: list[int]) -> dict[int, int]:
        return {
            cell_index: record["solution"]["cells"][cell_index]
            for cell_index in cell_indices
        }

    def rank_values(self, record: dict, puzzle: list[int], cell_index: int) -> list[tuple[int, float]]:
        solution_value = record["solution"]["cells"][cell_index]
        candidates = sorted(legal_candidates_for_puzzle(puzzle, cell_index))
        ranked = [(solution_value, 1.0)]
        ranked.extend((candidate, 0.1) for candidate in candidates if candidate != solution_value)
        return ranked


class WrongFirstPredictor:
    def predict_values(self, record: dict, puzzle: list[int], cell_indices: list[int]) -> dict[int, int]:
        return {
            cell_index: self.rank_values(record, puzzle, cell_index)[0][0]
            for cell_index in cell_indices
        }

    def rank_values(self, record: dict, puzzle: list[int], cell_index: int) -> list[tuple[int, float]]:
        solution_value = record["solution"]["cells"][cell_index]
        candidates = sorted(legal_candidates_for_puzzle(puzzle, cell_index))
        wrong_candidates = [candidate for candidate in candidates if candidate != solution_value]
        if not wrong_candidates:
            return [(solution_value, 1.0)]
        return [(wrong_candidates[0], 0.9), (solution_value, 0.8)]


class CorrectSecondPredictor:
    def predict_values(self, record: dict, puzzle: list[int], cell_indices: list[int]) -> dict[int, int]:
        return {
            cell_index: self.rank_values(record, puzzle, cell_index)[0][0]
            for cell_index in cell_indices
        }

    def rank_values(self, record: dict, puzzle: list[int], cell_index: int) -> list[tuple[int, float]]:
        solution_value = record["solution"]["cells"][cell_index]
        candidates = sorted(legal_candidates_for_puzzle(puzzle, cell_index))
        wrong_candidates = [candidate for candidate in candidates if candidate != solution_value]
        if not wrong_candidates:
            return [(solution_value, 1.0)]
        return [(wrong_candidates[0], 0.55), (solution_value, 0.45)]


def test_mine_failure_examples_collects_model_missed_states() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    examples = mine_failure_examples([record], WrongFirstPredictor(), max_examples_per_record=3)

    assert len(examples) == 3
    assert examples[0]["source_puzzle_id"] == "sample-001"
    assert examples[0]["puzzle_id"].startswith("sample-001:failure:")
    assert examples[0]["cell_index"] == 1
    assert examples[0]["label"] == 1
    assert examples[0]["puzzle"][1] == -1
    assert examples[0]["mined"]["top_prediction"] != examples[0]["label"]
    assert examples[0]["mined"]["true_rank"] == 2


def test_mine_failure_examples_can_collect_rank_margin_states() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    examples = mine_failure_examples(
        [record],
        CorrectSecondPredictor(),
        min_true_rank=2,
        max_examples_per_record=2,
    )

    assert len(examples) == 2
    assert examples[0]["mined"]["true_rank"] == 2
    assert examples[0]["mined"]["rank_margin"] > 0


def test_mine_failure_examples_skips_oracle_correct_states() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    examples = mine_failure_examples([record], OraclePredictor())

    assert examples == []


def test_write_failure_examples_filters_by_failed_report(tmp_path) -> None:
    records = list(load_jsonl("data/raw/sample_levels.jsonl"))[:2]
    report_path = tmp_path / "solve_report.json"
    output_path = tmp_path / "failures.jsonl"
    report_path.write_text(
        json.dumps(
            {
                "records": [
                    {"id": "sample-001", "solved": False},
                    {"id": "sample-002", "solved": True},
                ]
            }
        ),
        encoding="utf-8",
    )

    summary = write_failure_examples(
        records,
        WrongFirstPredictor(),
        output_path,
        failure_report_path=report_path,
        max_examples_per_record=2,
    )

    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert summary["record_count"] == 1
    assert summary["example_count"] == 2
    assert len(lines) == 2
    assert json.loads(lines[0])["source_puzzle_id"] == "sample-001"


def test_write_augmented_splits_appends_mined_examples_to_train_only(tmp_path) -> None:
    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    mined_path = tmp_path / "mined.jsonl"
    output_dir = tmp_path / "augmented"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)
    parent = json.loads((splits_dir/"train.jsonl").read_text().splitlines()[0])["puzzle_id"]
    mined_path.write_text(json.dumps(dict(puzzle_id="mined-1",source_puzzle_id=parent,label=1))+"\n")

    summary = write_augmented_splits(splits_dir, mined_path, output_dir)

    assert summary["train_original_count"] == 90
    assert summary["mined_count"] == 1
    assert summary["train_augmented_count"] == 91
    assert len((output_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()) == 91
    assert (output_dir / "val.jsonl").read_text(encoding="utf-8") == (
        splits_dir / "val.jsonl"
    ).read_text(encoding="utf-8")
    assert (output_dir / "test.jsonl").read_text(encoding="utf-8") == (
        splits_dir / "test.jsonl"
    ).read_text(encoding="utf-8")


def test_main_reports_missing_torch_when_dependency_is_not_installed(tmp_path, capsys) -> None:
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is installed")

    exit_code = main(
        [
            "data/raw/sample_levels.jsonl",
            "--model-path",
            str(tmp_path / "missing.pt"),
            "--output-path",
            str(tmp_path / "failures.jsonl"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Install with" in captured.err


def test_main_writes_mined_examples_with_torch_model(tmp_path, capsys) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.train_torch import train_torch_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "model.pt"
    output_path = tmp_path / "failures.jsonl"
    augmented_dir = tmp_path / "augmented"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)
    train_torch_from_splits(
        splits_dir,
        model_path=model_path,
        run_log_path=tmp_path / "model_run.json",
        epochs=1,
        batch_size=16,
        hidden_size=16,
        learning_rate=0.01,
        device_name="cpu",
        seed=0,
    )

    exit_code = main(
        [
            "data/raw/sample_levels.jsonl",
            "--model-path",
            str(model_path),
            "--output-path",
            str(output_path),
            "--augment-splits-dir",
            str(splits_dir),
            "--augmented-output-dir",
            str(augmented_dir),
            "--device",
            "cpu",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    summary = json.loads(captured.out)
    assert summary["output_path"] == str(output_path)
    parents = {json.loads(line)["puzzle_id"] for line in (splits_dir / "train.jsonl").read_text().splitlines()}
    mined = {json.loads(line)["source_puzzle_id"] for line in output_path.read_text().splitlines()}
    assert mined and mined <= parents
    assert summary["record_count"] == len(parents)
    assert (augmented_dir / "train.jsonl").exists()
