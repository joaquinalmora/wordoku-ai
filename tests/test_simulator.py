import json

from wordoku_ai.data import load_jsonl
from wordoku_ai.simulator import (
    OraclePredictor,
    build_simulator_payload,
    main,
    trace_record,
)
from wordoku_ai.solve_eval import legal_candidates_for_puzzle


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


def test_trace_record_greedy_records_replayable_steps() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    trace = trace_record(
        record,
        OraclePredictor(),
        model_label="Oracle",
        strategy="greedy",
    )

    assert trace["summary"]["solved"] is True
    assert trace["summary"]["status"] == "solved"
    assert trace["summary"]["filled_count"] == trace["puzzle"]["blank_count"]
    assert len(trace["events"]) == trace["puzzle"]["blank_count"]
    assert trace["events"][0]["cell_index"] == 1
    assert trace["events"][0]["board_before"][1] == -1
    assert trace["events"][0]["board_after"][1] == 1
    assert trace["events"][0]["chosen"]["is_correct"] is True
    assert trace["events"][0]["rankings"][0]["is_correct"] is True


def test_trace_record_beam_records_final_path_after_wrong_top_rank() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    trace = trace_record(
        record,
        WrongFirstPredictor(),
        model_label="Wrong first",
        strategy="beam",
        beam_width=32,
        max_nodes=5000,
    )

    assert trace["summary"]["solved"] is True
    assert trace["summary"]["status"] == "solved"
    assert trace["summary"]["nodes_expanded"] >= trace["puzzle"]["blank_count"]
    assert len(trace["events"]) == trace["puzzle"]["blank_count"]
    assert all(event["chosen"]["is_correct"] for event in trace["events"])
    assert trace["events"][0]["rankings"][0]["is_correct"] is False


def test_trace_record_beam_can_include_search_events() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    trace = trace_record(
        record,
        WrongFirstPredictor(),
        model_label="Wrong first",
        strategy="beam",
        beam_width=32,
        max_nodes=5000,
        include_search=True,
        max_search_events=8,
    )

    assert trace["search_events"]
    first = trace["search_events"][0]
    assert first["type"] == "expand"
    assert first["top_candidates"]
    assert first["children"]
    assert trace["summary"]["search_event_count"] == len(trace["search_events"])


def test_trace_record_beam_omits_search_events_by_default() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    trace = trace_record(
        record,
        WrongFirstPredictor(),
        model_label="Wrong first",
        strategy="beam",
        beam_width=32,
        max_nodes=5000,
    )

    assert "search_events" not in trace


def test_build_simulator_payload_groups_puzzles_and_runs() -> None:
    records = list(load_jsonl("data/raw/sample_levels.jsonl"))[:2]

    payload = build_simulator_payload(
        records,
        [
            {
                "id": "oracle",
                "label": "Oracle",
                "predictor": OraclePredictor(),
                "strategy": "greedy",
                "temperature": 1.0,
                "beam_width": 4,
                "max_nodes": 1000,
            }
        ],
    )

    encoded = json.dumps(payload)
    assert "sample-001" in encoded
    assert len(payload["puzzles"]) == 2
    assert len(payload["runs"]) == 2
    assert payload["runs"][0]["model"]["label"] == "Oracle"


def test_main_writes_static_simulator_for_selected_puzzle(tmp_path, capsys) -> None:
    exit_code = main(
        [
            "data/raw/sample_levels.jsonl",
            "--output-dir",
            str(tmp_path / "simulator"),
            "--puzzle-id",
            "sample-002",
            "--oracle-only",
        ]
    )

    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    payload = json.loads((tmp_path / "simulator" / "simulator-data.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert summary["puzzle_count"] == 1
    assert summary["run_count"] == 1
    assert (tmp_path / "simulator" / "index.html").exists()
    assert payload["puzzles"][0]["id"] == "sample-002"
