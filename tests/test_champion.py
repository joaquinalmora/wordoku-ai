import json

from wordoku_ai.champion import main, write_champion_report
from wordoku_ai.data import load_jsonl
from wordoku_ai.solve_eval import legal_candidates_for_puzzle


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


def test_write_champion_report_records_config_result_and_sweep(tmp_path) -> None:
    records = list(load_jsonl("data/raw/sample_levels.jsonl"))[:2]
    output_path = tmp_path / "champion.json"
    sweep_path = tmp_path / "runs" / "champion_sweep.json"
    markdown_path = tmp_path / "runs" / "champion_sweep.md"
    reports_dir = tmp_path / "runs" / "reports"

    champion = write_champion_report(
        records,
        OraclePredictor(),
        output_path=output_path,
        sweep_output_path=sweep_path,
        markdown_path=markdown_path,
        reports_dir=reports_dir,
        model_path="model.pt",
        raw_path="raw.jsonl",
        ids_from_examples="test.jsonl",
        training_run_path="runs/model.json",
        temperature=1.5,
        beam_width=2,
        max_nodes=500,
        git_commit="abc123",
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved == champion
    assert champion["champion_type"] == "wordoku_solver_champion"
    assert champion["git_commit"] == "abc123"
    assert champion["dataset"]["record_count"] == 2
    assert champion["model"]["known_training_run"] == "runs/model.json"
    assert champion["solver"]["temperature"] == 1.5
    assert "--beam-width" in champion["reproduce"]["command"]
    assert "2" in champion["reproduce"]["command"]
    assert "--max-nodes" in champion["reproduce"]["command"]
    assert "500" in champion["reproduce"]["command"]
    assert "--training-run-path" in champion["reproduce"]["command"]
    assert "runs/model.json" in champion["reproduce"]["command"]
    assert champion["result"]["solved_count"] == 2
    assert champion["result"]["solve_rate"] == 1.0
    assert sweep_path.exists()
    assert markdown_path.exists()
    assert (reports_dir / "beam2.json").exists()


def test_main_reports_missing_torch_for_default_checkpoint(tmp_path, capsys) -> None:
    exit_code = main(
        [
            "data/raw/sample_levels.jsonl",
            "--model-path",
            str(tmp_path / "missing.pt"),
            "--ids-from-examples",
            "data/raw/sample_levels.jsonl",
            "--output-path",
            str(tmp_path / "champion.json"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "error:" in captured.err
