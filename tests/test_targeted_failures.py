import json

from wordoku_ai.targeted_failures import (
    compare_outcome_reports,
    load_report_outcomes,
    select_target_ids,
    write_targeted_failure_dataset,
)


def test_compare_outcome_reports_and_selection(tmp_path):
    baseline_report = tmp_path / "baseline.json"
    challenger_report = tmp_path / "challenger.json"
    baseline_report.write_text(json.dumps({"records": [{"id": "a", "solved": True, "status": "solved", "filled_count": 2}, {"id": "b", "solved": False, "status": "failed", "filled_count": 1}, {"id": "c", "solved": False, "status": "stuck", "filled_count": 0}]}), encoding="utf-8")
    challenger_report.write_text(json.dumps({"records": [{"id": "a", "solved": True, "status": "solved", "filled_count": 2}, {"id": "b", "solved": True, "status": "solved", "filled_count": 2}, {"id": "c", "solved": False, "status": "stuck", "filled_count": 0}]}), encoding="utf-8")

    baseline = load_report_outcomes(baseline_report)
    assert baseline["a"]["solved"] is True
    summary = compare_outcome_reports(baseline_report, [challenger_report])
    assert summary["baseline"]["solve_count"] == 1
    assert summary["union_solved_count"] == 2
    assert summary["union_gain_over_baseline"] == 1
    assert summary["baseline"]["baseline_missed_count"] == 2
    assert set(summary["interesting_puzzles"]["baseline_misses"]) == {"b", "c"}
    assert set(summary["interesting_puzzles"]["baseline_misses_helped"]) == {"b"}
    assert set(summary["interesting_puzzles"]["disagreements"]) == {"b"}
    assert set(summary["interesting_puzzles"]["none_solved"]) == {"c"}
    assert select_target_ids(summary, "baseline_misses") == ["b", "c"]
    assert select_target_ids(summary, "challenger_help") == ["b"]
    assert select_target_ids(summary, "disagreements") == ["b"]
    assert select_target_ids(summary, "none_solved") == ["c"]
    assert set(select_target_ids(summary, "all_targeted")) == {"b", "c"}


def test_write_targeted_failure_dataset_filters_allowed_ids_and_mines(tmp_path, monkeypatch):
    raw_path = "data/raw/sample_levels.jsonl"
    baseline_report = tmp_path / "baseline.json"
    challenger_report = tmp_path / "challenger.json"
    baseline_report.write_text(json.dumps({"records": [{"id": "sample-001", "solved": False, "status": "failed"}, {"id": "sample-002", "solved": False, "status": "failed"}]}), encoding="utf-8")
    challenger_report.write_text(json.dumps({"records": [{"id": "sample-001", "solved": True, "status": "solved"}, {"id": "sample-002", "solved": False, "status": "failed"}]}), encoding="utf-8")
    examples = tmp_path / "out.jsonl"
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "train.jsonl").write_text(json.dumps({"puzzle_id":"sample-001"})+"\n", encoding="utf-8")
    (splits / "val.jsonl").write_text("\n", encoding="utf-8")
    (splits / "test.jsonl").write_text("\n", encoding="utf-8")
    allowed = tmp_path / "allowed.jsonl"
    allowed.write_text(json.dumps({"puzzle_id": "sample-001"}) + "\n", encoding="utf-8")

    class FakePredictor:
        def rank_values(self, record, puzzle, cell_index):
            return [(0, 0.9)]

    monkeypatch.setattr("wordoku_ai.targeted_failures.load_torch_predictor", lambda *args, **kwargs: FakePredictor())
    monkeypatch.setattr("wordoku_ai.targeted_failures.select_target_ids", lambda summary, mode: ["sample-001"])
    summary = write_targeted_failure_dataset(
        raw_path,
        "model.pt",
        examples,
        baseline_report_path=baseline_report,
        challenger_report_paths=(challenger_report,),
        ids_from_examples=allowed,
        splits_dir=splits,
        augmented_output_dir=tmp_path / "aug",
        selection_mode="all_targeted",
        max_steps=1,
        min_true_rank=2,
    )
    assert summary["allowed_id_count"] == 1
    assert summary["dropped_not_allowed_count"] >= 0


def test_missing_torch_cli_returns_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("wordoku_ai.targeted_failures.importlib.util.find_spec", lambda name: None)
    from wordoku_ai.targeted_failures import main

    exit_code = main([str(tmp_path / "raw.jsonl"), "--baseline-model-path", "model.pt", "--baseline-report-path", "baseline.json", "--output-examples-path", str(tmp_path / "out.jsonl")])
    err = capsys.readouterr().err
    assert exit_code == 1
    assert "PyTorch is not installed" in err
