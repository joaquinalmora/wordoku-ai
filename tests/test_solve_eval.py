import importlib.util
import json

import pytest

from wordoku_ai.data import load_jsonl
from wordoku_ai.solve_eval import (
    evaluate_record,
    evaluate_record_adaptive_beam,
    filter_records_by_example_ids,
    main,
    write_solve_report,
)


def demo(i=1):
    return list(load_jsonl("experiments/clean/demo.jsonl"))[i]


def test_adaptive_recovers_real_width_two_failure():
    record = demo()
    attempts = [(2, 500, None), (4, 500, None)]
    result = evaluate_record_adaptive_beam(record, "uniform", attempts, prune_contradictions=True)
    runs = result["adaptive_attempts"]
    assert [r["solved"] for r in runs] == [False, True]
    assert result["nodes_expanded"] == sum(r["nodes_expanded"] for r in runs)
    assert result["solve_seconds"] == sum(r["solve_seconds"] for r in runs)
    assert result["board"] == record["solution"]["cells"]
    assert runs[0]["status"] == "contradiction_pruned"


def test_score_mode_changes_actual_surviving_path():
    record = demo(6)

    def solve(mode):
        return evaluate_record(
            record,
            "uniform",
            strategy="beam",
            beam_width=2,
            prune_contradictions=True,
            score_mode=mode,
        )

    assert solve("log_prob")["solved"]
    assert not solve("rank")["solved"]


def test_search_against_independent_row_major_solver():
    from wordoku_ai.search import search

    record = demo()
    board = [-1 if v is None else v for v in record["puzzle"]["cells"]]

    def solve(grid):
        if -1 not in grid:
            return grid
        i = grid.index(-1)
        row, col = divmod(i, 9)
        used = set(grid[9 * row : 9 * row + 9] + grid[col::9])
        used.update(
            grid[9 * r + c]
            for r in range(row // 3 * 3, row // 3 * 3 + 3)
            for c in range(col // 3 * 3, col // 3 * 3 + 3)
        )
        for value in sorted(set(range(9)) - used):
            answer = solve(grid[:i] + [value] + grid[i + 1 :])
            if answer:
                return answer

    independent = solve(board)
    assert independent == search(board, beam_width=4)["board"]
    assert independent == search(board, strategy="backtrack")["board"]


def test_scoring_never_redirects_search_to_another_completion():
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))
    record["puzzle"] = dict(cells=[None] * 81, givensMask=[0] * 81, givenCount=0)
    result = evaluate_record(record, "uniform", strategy="backtrack", prune_contradictions=True)
    assert result["status"] == "completed_wrong"
    assert -1 not in result["board"]
    record["solution"]["cells"] = result["board"]
    rescored = evaluate_record(record, "uniform", strategy="backtrack", prune_contradictions=True)
    assert rescored["solved"] and rescored["nodes_expanded"] == result["nodes_expanded"]


def test_report_roundtrip_and_difficulty(tmp_path):
    records = [demo(), demo(3)]
    report = write_solve_report(
        records,
        "uniform",
        tmp_path / "r.json",
        strategy="beam",
        beam_width=4,
        prune_contradictions=True,
    )
    assert report == json.loads((tmp_path / "r.json").read_text())
    assert report["solved_count"] == 2
    assert report["difficulty"]["target-27"]["solved_count"] == 1
    assert (
        0 < report["branch_correct"] < report["branch_decisions"] < report["total_nodes_expanded"]
    )


def test_write_solve_report_adaptive_preserves_search_metadata(tmp_path) -> None:
    records = list(load_jsonl("data/raw/sample_levels.jsonl"))[:1]
    output_path = tmp_path / "adaptive_report.json"

    report = write_solve_report(
        records,
        "uniform",
        output_path,
        strategy="adaptive_beam",
        adaptive_attempts=[(32, 8000, None), (64, 16000, None)],
        prune_contradictions=True,
        cell_selector="mrv",
        score_mode="log_prob",
    )

    assert report["strategy"] == "adaptive_beam"
    assert report["adaptive_attempts"] == [(32, 8000, None), (64, 16000, None)]
    assert report["prune_contradictions"] is True
    assert report["cell_selector"] == "mrv"
    assert report["score_mode"] == "log_prob"
    assert report["records"][0]["adaptive_attempts"][0]["beam_width"] == 32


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
            str(splits_dir / "val.jsonl"),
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
            str(splits_dir / "val.jsonl"),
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


def test_main_passes_progress_controls_to_report_writer(monkeypatch, tmp_path) -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")

    captured = {}

    def fake_write_solve_report(*args, **kwargs):
        captured.update(kwargs)
        return {"report_path": str(tmp_path / "report.json"), "strategy": "greedy"}

    monkeypatch.setattr("wordoku_ai.solve_eval.write_solve_report", fake_write_solve_report)
    monkeypatch.setattr(
        "wordoku_ai.solve_eval.load_torch_predictor",
        lambda *args, **kwargs: "uniform",
    )

    exit_code = main(
        [
            "data/raw/sample_levels.jsonl",
            "--model-path",
            str(tmp_path / "model.pt"),
            "--report-path",
            str(tmp_path / "report.json"),
            "--no-progress",
        ]
    )

    assert exit_code == 0
    assert captured["progress"] is False
