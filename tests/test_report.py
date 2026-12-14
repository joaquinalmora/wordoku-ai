import json

from wordoku_ai.report import load_report_data, main, write_html_report


def test_load_report_data_groups_training_and_sweep_runs(tmp_path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    (runs_dir / "train.json").write_text(
        json.dumps(
            {
                "model_type": "torch_mlp",
                "model_path": "experiments/model.pt",
                "epochs": 2,
                "status": "running",
                "completed_epochs": 1,
                "epoch_history": [
                    {
                        "epoch": 1,
                        "train_loss": 1.2,
                        "val_accuracy": 0.4,
                        "train_seconds": 0.5,
                        "examples_per_second": 100.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (runs_dir / "sweep.json").write_text(
        json.dumps(
            {
                "sweep_type": "solve_strategy_sweep",
                "model_path": "experiments/model.pt",
                "record_count": 2,
                "results": [
                    {
                        "name": "beam4",
                        "solved_count": 1,
                        "record_count": 2,
                        "solve_rate": 0.5,
                        "hard_solve_rate": 0.25,
                        "average_model_calls": 10.0,
                        "average_solve_seconds": 0.01,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    report_data = load_report_data(runs_dir)

    assert len(report_data["training_runs"]) == 1
    assert len(report_data["solve_sweeps"]) == 1
    assert report_data["training_runs"][0]["status"] == "running"
    assert report_data["solve_sweeps"][0]["results"][0]["name"] == "beam4"


def test_write_html_report_renders_training_and_solve_metrics(tmp_path) -> None:
    runs_dir = tmp_path / "runs"
    output_path = tmp_path / "reports" / "index.html"
    runs_dir.mkdir()
    (runs_dir / "train.json").write_text(
        json.dumps(
            {
                "model_type": "torch_mlp",
                "model_path": "experiments/model.pt",
                "epochs": 1,
                "status": "complete",
                "completed_epochs": 1,
                "epoch_history": [
                    {
                        "epoch": 1,
                        "train_loss": 0.9,
                        "val_accuracy": 0.5,
                        "train_seconds": 0.2,
                        "examples_per_second": 200.0,
                    }
                ],
                "accuracy": {"test": 0.45},
            }
        ),
        encoding="utf-8",
    )
    (runs_dir / "sweep.json").write_text(
        json.dumps(
            {
                "sweep_type": "solve_strategy_sweep",
                "model_path": "experiments/model.pt",
                "record_count": 2,
                "results": [
                    {
                        "name": "greedy",
                        "solved_count": 1,
                        "record_count": 2,
                        "solve_rate": 0.5,
                        "easy_solve_rate": 1.0,
                        "medium_solve_rate": 0.0,
                        "hard_solve_rate": 0.0,
                        "average_model_calls": 8.0,
                        "average_solve_seconds": 0.01,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "champion_20260613.json").write_text(
        json.dumps(
            {
                "champion_type": "wordoku_solver_champion",
                "model": {"path": "experiments/model.pt"},
                "solver": {"beam_width": 8, "temperature": 1.5},
                "result": {
                    "solved_count": 2,
                    "record_count": 2,
                    "solve_rate": 1.0,
                    "hard_solve_rate": 1.0,
                    "average_solve_seconds": 0.01,
                },
            }
        ),
        encoding="utf-8",
    )

    summary = write_html_report(runs_dir, output_path, refresh_seconds=5)
    html = output_path.read_text(encoding="utf-8")

    assert summary["output_path"] == str(output_path)
    assert summary["training_run_count"] == 1
    assert summary["solve_sweep_count"] == 1
    assert '<meta http-equiv="refresh" content="5">' in html
    assert "Champion" in html
    assert "Training Progress" in html
    assert "Solve Sweeps" in html
    assert "Speed Benchmarks" in html
    assert "experiments/model.pt" in html
    assert "greedy" in html


def test_main_writes_report_and_prints_summary(tmp_path, capsys) -> None:
    runs_dir = tmp_path / "runs"
    output_path = tmp_path / "index.html"
    runs_dir.mkdir()
    (runs_dir / "train.json").write_text(
        json.dumps({"model_type": "torch_mlp", "model_path": "model.pt", "epoch_history": []}),
        encoding="utf-8",
    )

    exit_code = main([str(runs_dir), "--output-path", str(output_path)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out)["output_path"] == str(output_path)
    assert output_path.exists()


def test_report_uses_frozen_selection_even_with_archived_champions(tmp_path):
    from pathlib import Path
    from wordoku_ai.lab import discover_model_registry
    from wordoku_ai.benchmark import MANIFEST, read

    log = read(MANIFEST.with_name("test.json"))["results"]["mlp-adaptive"]
    report = tmp_path / "report.html"
    write_html_report("experiments/runs", report)
    html = report.read_text()
    assert f"{log['solved_count']}/{log['record_count']}" in html
    assert "Adaptive beam 32 / 64 / 128" in html
    checkpoint = Path(read(MANIFEST)["checkpoint"]["path"]).resolve()
    models = discover_model_registry(Path("experiments/runs").resolve(), Path("experiments").resolve())
    matching = [item for item in models if Path(item["model_path"]).resolve() == checkpoint]
    assert len(matching) == 1
    assert matching[0]["status"] == "selected"


def test_archive_renders_its_own_attempt_widths(tmp_path):
    from pathlib import Path
    import shutil
    runs = tmp_path/"runs"
    runs.mkdir()
    archive=Path("experiments/champion_20260617.json")
    shutil.copy(archive,tmp_path/archive.name)
    path=tmp_path/"report.html"
    write_html_report(runs,path)
    attempts=json.loads(archive.read_text())["solver"]["adaptive_attempts"]
    assert "Adaptive beam " + " / ".join(str(a["beam_width"]) for a in attempts) in path.read_text()
