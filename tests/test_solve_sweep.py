import importlib.util
import json

import pytest

from wordoku_ai.data import load_jsonl
from wordoku_ai.solve_eval import legal_candidates_for_puzzle
from wordoku_ai.solve_sweep import (
    SolveConfig,
    TemperatureScaledPredictor,
    main,
    parse_config,
    write_solve_sweep,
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


def test_parse_config_accepts_greedy_and_beam() -> None:
    assert parse_config("greedy") == SolveConfig(name="greedy", strategy="greedy")
    assert parse_config("beam:8:2000") == SolveConfig(
        name="beam8",
        strategy="beam",
        beam_width=8,
        max_nodes=2000,
    )


def test_parse_config_accepts_adaptive_beam_policy() -> None:
    config = parse_config("adaptive:32:8000,64:16000,128:32000")

    assert config == SolveConfig(
        name="adaptive-32-64-128",
        strategy="adaptive_beam",
        adaptive_attempts=((32, 8000, None), (64, 16000, None), (128, 32000, None)),
    )


def test_write_solve_sweep_writes_reports_json_and_markdown(tmp_path) -> None:
    records = list(load_jsonl("data/raw/sample_levels.jsonl"))[:2]
    output_path = tmp_path / "sweep.json"
    markdown_path = tmp_path / "sweep.md"
    reports_dir = tmp_path / "reports"

    sweep = write_solve_sweep(
        records,
        OraclePredictor(),
        configs=[
            SolveConfig(name="greedy", strategy="greedy"),
            SolveConfig(name="beam2", strategy="beam", beam_width=2, max_nodes=500),
        ],
        output_path=output_path,
        markdown_path=markdown_path,
        reports_dir=reports_dir,
        model_path="model.pt",
        temperature=1.5,
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert saved == sweep
    assert sweep["sweep_type"] == "solve_strategy_sweep"
    assert sweep["temperature"] == 1.5
    assert sweep["cell_selector"] == "mrv"
    assert sweep["score_mode"] == "log_prob"
    assert sweep["prune_contradictions"] is False
    assert sweep["record_count"] == 2
    assert [row["name"] for row in sweep["results"]] == ["greedy", "beam2"]
    assert all(row["solve_rate"] == 1.0 for row in sweep["results"])
    assert (reports_dir / "greedy.json").exists()
    assert (reports_dir / "beam2.json").exists()
    assert "| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg seconds | Report |" in markdown


def test_write_solve_sweep_supports_adaptive_attempt_metadata(monkeypatch, tmp_path) -> None:
    records = list(load_jsonl("data/raw/sample_levels.jsonl"))[:1]
    output_path = tmp_path / "sweep.json"
    markdown_path = tmp_path / "sweep.md"
    reports_dir = tmp_path / "reports"

    def fake_write_solve_report(*args, **kwargs):
        return {
            "strategy": "adaptive_beam",
            "beam_width": 128,
            "max_nodes": 32000,
            "max_seconds": None,
            "adaptive_attempts": [
                {"beam_width": 32, "max_nodes": 8000, "max_seconds": None, "status": "wrong_prediction", "solved": False, "model_calls": 5, "nodes_expanded": 5, "solve_seconds": 1.0},
                {"beam_width": 64, "max_nodes": 16000, "max_seconds": None, "status": "solved", "solved": True, "model_calls": 7, "nodes_expanded": 7, "solve_seconds": 2.0},
            ],
            "prune_contradictions": False,
            "cell_selector": "mrv",
            "score_mode": "log_prob",
            "report_path": str(reports_dir / "adaptive.json"),
            "record_count": 1,
            "solved_count": 1,
            "solve_rate": 1.0,
            "total_model_calls": 12,
            "average_model_calls": 12.0,
            "average_nodes_expanded": 12.0,
            "average_solve_seconds": 3.0,
            "median_solve_seconds": 3.0,
            "status_counts": {"solved": 1},
            "difficulty": {"hard": {"solve_rate": 1.0}},
        }

    monkeypatch.setattr("wordoku_ai.solve_sweep.write_solve_report", fake_write_solve_report)

    sweep = write_solve_sweep(
        records,
        OraclePredictor(),
        configs=[parse_config("adaptive:32:8000,64:16000,128:32000")],
        output_path=output_path,
        markdown_path=markdown_path,
        reports_dir=reports_dir,
        model_path="model.pt",
    )

    assert sweep["results"][0]["adaptive_attempts"] == [
        {"beam_width": 32, "max_nodes": 8000, "max_seconds": None, "status": "wrong_prediction", "solved": False, "model_calls": 5, "nodes_expanded": 5, "solve_seconds": 1.0},
        {"beam_width": 64, "max_nodes": 16000, "max_seconds": None, "status": "solved", "solved": True, "model_calls": 7, "nodes_expanded": 7, "solve_seconds": 2.0},
    ]


def test_temperature_scaled_predictor_changes_probabilities_without_reordering() -> None:
    class FixedPredictor:
        def predict_values(self, record, puzzle, cell_indices):
            return {cell_index: 0 for cell_index in cell_indices}

        def rank_values(self, record, puzzle, cell_index):
            return [(0, 0.8), (1, 0.2)]

    scaled = TemperatureScaledPredictor(FixedPredictor(), temperature=2.0)

    ranking = scaled.rank_values({}, [-1] * 81, 0)

    assert [value for value, _ in ranking] == [0, 1]
    assert ranking[0][1] < 0.8
    assert abs(sum(probability for _, probability in ranking) - 1.0) < 1e-9


def test_main_reports_missing_torch_when_dependency_is_not_installed(tmp_path, capsys) -> None:
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is installed")

    exit_code = main(
        [
            "data/raw/sample_levels.jsonl",
            "--model-path",
            str(tmp_path / "missing.pt"),
            "--output-path",
            str(tmp_path / "sweep.json"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Install with" in captured.err


def test_main_writes_sweep_with_torch_model(tmp_path, capsys) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_torch import train_torch_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "model.pt"
    output_path = tmp_path / "sweep.json"
    markdown_path = tmp_path / "sweep.md"
    reports_dir = tmp_path / "reports"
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
            "--ids-from-examples",
            str(splits_dir / "test.jsonl"),
            "--output-path",
            str(output_path),
            "--markdown-path",
            str(markdown_path),
            "--reports-dir",
            str(reports_dir),
            "--config",
            "greedy",
            "--config",
            "beam:2:100",
            "--limit",
            "2",
            "--device",
            "cpu",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    output = json.loads(captured.out)
    assert output["output_path"] == str(output_path)
    assert output_path.exists()
    assert markdown_path.exists()


def test_main_passes_progress_controls_to_sweep_writer(monkeypatch, tmp_path) -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")

    captured = {}

    def fake_write_solve_sweep(*args, **kwargs):
        captured.update(kwargs)
        return {"output_path": str(tmp_path / "sweep.json"), "results": []}

    monkeypatch.setattr("wordoku_ai.solve_sweep.write_solve_sweep", fake_write_solve_sweep)
    monkeypatch.setattr(
        "wordoku_ai.solve_sweep.load_torch_predictor",
        lambda *args, **kwargs: OraclePredictor(),
    )

    exit_code = main(
        [
            "data/raw/sample_levels.jsonl",
            "--model-path",
            str(tmp_path / "model.pt"),
            "--output-path",
            str(tmp_path / "sweep.json"),
            "--markdown-path",
            str(tmp_path / "sweep.md"),
            "--reports-dir",
            str(tmp_path / "reports"),
            "--no-progress",
        ]
    )

    assert exit_code == 0
    assert captured["progress"] is False


def test_main_passes_global_knobs_to_sweep_writer(monkeypatch, tmp_path) -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")

    captured = {}

    def fake_write_solve_sweep(*args, **kwargs):
        captured.update(kwargs)
        return {"output_path": str(tmp_path / "sweep.json"), "results": []}

    monkeypatch.setattr("wordoku_ai.solve_sweep.write_solve_sweep", fake_write_solve_sweep)
    monkeypatch.setattr(
        "wordoku_ai.solve_sweep.load_torch_predictor",
        lambda *args, **kwargs: OraclePredictor(),
    )

    exit_code = main(
        [
            "data/raw/sample_levels.jsonl",
            "--model-path",
            str(tmp_path / "model.pt"),
            "--output-path",
            str(tmp_path / "sweep.json"),
            "--markdown-path",
            str(tmp_path / "sweep.md"),
            "--reports-dir",
            str(tmp_path / "reports"),
            "--prune-contradictions",
            "--cell-selector",
            "first",
            "--score-mode",
            "prob",
        ]
    )

    assert exit_code == 0
    assert captured["prune_contradictions"] is True
    assert captured["cell_selector"] == "first"
    assert captured["score_mode"] == "prob"
