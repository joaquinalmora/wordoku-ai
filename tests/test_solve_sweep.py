import importlib.util
import json

import pytest

from wordoku_ai.data import load_jsonl
from wordoku_ai.solve_sweep import (
    SolveConfig,
    TemperatureScaledPredictor,
    main,
    parse_config,
    write_solve_sweep,
)


def test_parse_config_accepts_greedy_and_beam() -> None:
    assert parse_config("greedy") == SolveConfig(name="greedy", strategy="greedy")
    assert parse_config("beam:8:2000") == SolveConfig(
        name="beam8-cap2000",
        strategy="beam",
        beam_width=8,
        max_nodes=2000,
    )


def test_parse_config_accepts_adaptive_beam_policy() -> None:
    config = parse_config("adaptive:32:8000,64:16000,128:32000")

    assert config == SolveConfig(
        name="adaptive-32-cap8000-64-cap16000-128-cap32000",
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
        "uniform",
        configs=[
            SolveConfig(name="greedy", strategy="greedy"),
            SolveConfig(name="beam2", strategy="beam", beam_width=2, max_nodes=500),
        ],
        output_path=output_path,
        markdown_path=markdown_path,
        reports_dir=reports_dir,
        model_path="model.pt",
        temperature=1.0,
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert saved == sweep
    assert sweep["sweep_type"] == "solve_strategy_sweep"
    assert sweep["temperature"] == 1.0
    assert sweep["cell_selector"] == "mrv"
    assert sweep["score_mode"] == "log_prob"
    assert sweep["prune_contradictions"] is False
    assert sweep["record_count"] == 2
    assert [row["name"] for row in sweep["results"]] == ["greedy", "beam2"]
    assert all(row["total_model_calls"] == 0 for row in sweep["results"])
    assert (reports_dir / "greedy.json").exists()
    assert (reports_dir / "beam2.json").exists()
    assert f"{sweep['results'][0]['p95_solve_seconds']:.4f}" in markdown


def test_effective_settings_and_real_attempts(tmp_path):
    record = list(load_jsonl("experiments/clean/demo.jsonl"))[1]
    sweep = write_solve_sweep(
        [record],
        "uniform",
        configs=[parse_config("adaptive:2:500,4:500")],
        output_path=tmp_path / "s.json",
        markdown_path=tmp_path / "s.md",
        reports_dir=tmp_path,
        model_path=None,
        prune_contradictions=True,
        score_mode="log_prob",
    )
    report = json.loads((tmp_path / "adaptive-2-cap500-4-cap500.json").read_text())
    assert sweep["configs"][0]["prune_contradictions"] is True
    assert report["prune_contradictions"] is True
    assert sweep["configs"][0]["beam_width"] is None
    assert len(report["records"][0]["adaptive_attempts"]) == 2
    assert sweep["results"][0]["p95_solve_seconds"] == report["records"][0]["solve_seconds"]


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
            str(splits_dir / "val.jsonl"),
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
        lambda *args, **kwargs: "uniform",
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
        lambda *args, **kwargs: "uniform",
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


def test_two_caps_at_one_width_write_distinct_reports(tmp_path):
    records = list(load_jsonl("data/raw/sample_levels.jsonl"))
    configs = [parse_config(f"beam:8:{cap}") for cap in (75, 150)]
    write_solve_sweep(
        records,
        "uniform",
        configs=configs,
        output_path=tmp_path / "s.json",
        markdown_path=tmp_path / "s.md",
        reports_dir=tmp_path,
        model_path=None,
    )
    for cap in (75, 150):
        report = json.loads((tmp_path / f"beam8-cap{cap}.json").read_text())
        assert report["max_nodes"] == cap


def test_default_fixed_sweeps_share_the_parser_names():
    from wordoku_ai.solve_sweep import DEFAULT_CONFIGS

    for config in DEFAULT_CONFIGS:
        if config.strategy == "beam":
            assert parse_config(f"beam:{config.beam_width}:{config.max_nodes}") == config


def test_adaptive_budgets_write_distinct_reports(tmp_path):
    configs = [
        parse_config(f"adaptive:2:100,4:{budget}")
        for budget in ("200", "300", "300:0.5", "300:1")
    ]
    write_solve_sweep(
        list(load_jsonl("data/raw/sample_levels.jsonl"))[:1],
        "uniform",
        configs=configs,
        output_path=tmp_path / "sweep.json",
        markdown_path=tmp_path / "sweep.md",
        reports_dir=tmp_path / "reports",
        model_path=None,
    )
    for config in configs:
        report = json.loads((tmp_path / "reports" / f"{config.name}.json").read_text())
        assert report["adaptive_attempts"] == [list(a) for a in config.adaptive_attempts]
