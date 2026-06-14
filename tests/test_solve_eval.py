import importlib.util
import json

import pytest

from wordoku_ai.data import load_jsonl
from wordoku_ai.solve_eval import (
    evaluate_record,
    filter_records_by_example_ids,
    legal_candidates_for_puzzle,
    main,
    write_solve_report,
)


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


class WrongPredictor:
    def predict_values(self, record: dict, puzzle: list[int], cell_indices: list[int]) -> dict[int, int]:
        predictions = {}
        for cell_index in cell_indices:
            solution_value = record["solution"]["cells"][cell_index]
            candidates = sorted(legal_candidates_for_puzzle(puzzle, cell_index) - {solution_value})
            predictions[cell_index] = candidates[0] if candidates else (solution_value + 1) % 9
        return predictions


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


def test_evaluate_record_solves_with_oracle_predictor() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    result = evaluate_record(record, OraclePredictor())

    assert result["solved"] is True
    assert result["status"] == "solved"
    assert result["blank_count"] == 48
    assert result["filled_count"] == 48
    assert result["model_calls"] == 48
    assert result["incorrect_predictions"] == 0
    assert result["illegal_predictions"] == 0
    assert result["solve_seconds"] >= 0


def test_evaluate_record_beam_solves_with_oracle_predictor() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    result = evaluate_record(record, OraclePredictor(), strategy="beam", beam_width=2, max_nodes=500)

    assert result["solved"] is True
    assert result["strategy"] == "beam"
    assert result["status"] == "solved"
    assert result["nodes_expanded"] >= result["blank_count"]
    assert result["model_calls"] >= result["blank_count"]


def test_beam_can_recover_when_top_prediction_is_wrong() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    greedy_result = evaluate_record(record, WrongFirstPredictor(), strategy="greedy")
    beam_result = evaluate_record(record, WrongFirstPredictor(), strategy="beam", beam_width=32, max_nodes=5000)

    assert greedy_result["solved"] is False
    assert greedy_result["status"] == "wrong_prediction"
    assert beam_result["solved"] is True
    assert beam_result["status"] == "solved"


def test_evaluate_record_stops_on_wrong_prediction() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    result = evaluate_record(record, WrongPredictor())

    assert result["solved"] is False
    assert result["status"] == "wrong_prediction"
    assert result["incorrect_predictions"] == 1
    assert result["filled_count"] == 0


def test_write_solve_report_summarizes_records(tmp_path) -> None:
    records = list(load_jsonl("data/raw/sample_levels.jsonl"))[:2]
    output_path = tmp_path / "solve_report.json"

    report = write_solve_report(records, OraclePredictor(), output_path, strategy="beam", beam_width=2)

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved == report
    assert report["record_count"] == 2
    assert report["strategy"] == "beam"
    assert report["beam_width"] == 2
    assert report["solved_count"] == 2
    assert report["solve_rate"] == 1.0
    assert report["status_counts"] == {"solved": 2}
    assert report["difficulty"]["easy"]["solved_count"] == 1
    assert report["difficulty"]["medium"]["solved_count"] == 1
    assert report["total_model_calls"] == sum(result["model_calls"] for result in report["records"])
    assert report["total_nodes_expanded"] == sum(result["nodes_expanded"] for result in report["records"])
    assert report["average_solve_seconds"] >= 0


def test_filter_records_by_example_ids_keeps_requested_puzzles(tmp_path) -> None:
    examples_path = tmp_path / "examples.jsonl"
    examples_path.write_text(
        '{"puzzle_id":"sample-002"}\n{"puzzle_id":"sample-002"}\n',
        encoding="utf-8",
    )
    records = list(load_jsonl("data/raw/sample_levels.jsonl"))

    filtered = filter_records_by_example_ids(records, examples_path)

    assert [record["id"] for record in filtered] == ["sample-002"]


def test_main_reports_missing_torch_when_dependency_is_not_installed(tmp_path, capsys) -> None:
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is installed")

    exit_code = main(
        [
            "data/raw/sample_levels.jsonl",
            "--model-path",
            str(tmp_path / "missing.pt"),
            "--report-path",
            str(tmp_path / "report.json"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Install with" in captured.err


def test_main_writes_report_with_torch_model(tmp_path, capsys) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_torch import train_torch_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "model.pt"
    report_path = tmp_path / "report.json"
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
            "--report-path",
            str(report_path),
            "--ids-from-examples",
            str(splits_dir / "test.jsonl"),
            "--strategy",
            "beam",
            "--beam-width",
            "2",
            "--max-nodes",
            "100",
            "--limit",
            "2",
            "--device",
            "cpu",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    output = json.loads(captured.out)
    assert output["report_path"] == str(report_path)
    assert output["strategy"] == "beam"
    assert report_path.exists()


def test_main_writes_report_with_board_model(tmp_path, capsys) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_board import train_board_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "board_model.pt"
    report_path = tmp_path / "report.json"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)
    train_board_from_splits(
        splits_dir,
        model_path=model_path,
        run_log_path=tmp_path / "board_run.json",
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
            "--report-path",
            str(report_path),
            "--ids-from-examples",
            str(splits_dir / "test.jsonl"),
            "--strategy",
            "beam",
            "--beam-width",
            "2",
            "--max-nodes",
            "100",
            "--limit",
            "2",
            "--device",
            "cpu",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    output = json.loads(captured.out)
    assert output["model_path"] == str(model_path)
    assert output["report_path"] == str(report_path)
