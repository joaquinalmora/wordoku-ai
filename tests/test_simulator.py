import json
import pytest
from wordoku_ai.data import load_jsonl
from wordoku_ai.simulator import trace_record, main
from wordoku_ai.solve_eval import evaluate_record

DEMO = "experiments/clean/demo.jsonl"


@pytest.mark.parametrize("policy", ["uniform", "lcv"])
@pytest.mark.parametrize("strategy", ["greedy", "beam", "backtrack", "adaptive_beam"])
def test_trace_and_eval_identical(policy, strategy):
    record = list(load_jsonl(DEMO))[1]
    settings = dict(
        strategy=strategy,
        beam_width=4,
        prune_contradictions=True,
        adaptive_attempts=[(2, 500, None), (4, 500, None)],
    )
    trace = trace_record(
        record, policy, model_label=policy, include_search=True, max_search_events=500, **settings
    )
    result = evaluate_record(record, policy, **settings)
    for key in (
        "nodes_expanded",
        "solved",
        "status",
        "model_calls",
        "forced_moves",
        "contradictions",
    ):
        assert trace["summary"][key] == result[key]
    board = trace["puzzle"]["initial_board"]
    for event in trace["events"]:
        assert event["board_before"] == board
        assert board[event["cell_index"]] == -1
        board = board.copy()
        board[event["cell_index"]] = event["chosen"]["value"]
        assert board == event["board_after"]
    assert board == result["board"]
    assert sum(e["type"] == "expand" for e in trace["search_events"]) == result["nodes_expanded"]
    if strategy == "adaptive_beam" and policy == "uniform":
        assert {e["attempt"] for e in trace["search_events"]} == {1, 2}
        assert any(e["type"] == "prune" for e in trace["search_events"])
        assert any(e.get("dropped", 0) > 0 for e in trace["search_events"])
        assert all(e["chosen"]["is_correct"] for e in trace["events"])


def test_trace_bound_preserves_actual_outcome():
    record = list(load_jsonl(DEMO))[1]
    trace = trace_record(
        record,
        "uniform",
        model_label="Legal",
        strategy="beam",
        beam_width=4,
        include_search=True,
        max_search_events=3,
    )
    assert len(trace["search_events"]) == 3 and trace["summary"]["search_events_truncated"]
    assert trace["events"][-1]["board_after"] == record["solution"]["cells"]
    assert "search_events" not in trace_record(record, "uniform", model_label="Legal")


def test_main_writes_static_simulator_for_selected_puzzle(tmp_path):
    assert (
        main(
            [
                DEMO,
                "--output-dir",
                str(tmp_path),
                "--puzzle-id",
                "research-20261214-2",
                "--baseline",
                "uniform",
            ]
        )
        == 0
    )
    payload = json.loads((tmp_path / "simulator-data.json").read_text())
    assert (tmp_path / "index.html").exists()
    assert len(payload["runs"]) == 1 and payload["runs"][0]["trace"]["search_events"]


def test_bundled_replay_shows_real_cuts_and_widening():
    from pathlib import Path
    runs = json.loads(Path("experiments/simulator/simulator-data.json").read_text())["runs"]
    traces = [run["trace"] for run in runs]
    assert any(e.get("dropped",0) for t in traces for e in t["search_events"])
    assert any(t["summary"]["solved"] and any(e["attempt"] > 1 for e in t["search_events"])
               for t in traces)
    for t in traces:
        assert not t["summary"]["search_events_truncated"]
        for e in t["search_events"]:
            if "kept" in e:
                assert len(e["children"]) == len(e["kept"]) + e["dropped"] + len(e["rejected"])


def test_default_export_starts_with_successful_adaptive_retry(tmp_path):
    pytest.importorskip("torch")
    assert main(["--limit","1","--output-dir",str(tmp_path)])==0
    traces=json.loads((tmp_path/"simulator-data.json").read_text())["runs"]
    trace=traces[0]["trace"]
    assert trace["summary"]["solved"]
    assert len(trace["summary"]["adaptive_attempts"])>1
    assert {e["attempt"] for e in trace["search_events"]} >= {1,2}
