from wordoku_ai.data import load_jsonl
from wordoku_ai.solve_eval import evaluate_record, write_solve_report
from wordoku_ai.search import search, legal_candidates_for_puzzle


class Counter:
    def __init__(self):
        self.calls = []

    def rank_values(self, record, board, index):
        assert set(record) == {"id", "puzzle"} and set(record["puzzle"]) == {"givensMask"}
        self.calls.append(index)
        options = sorted(legal_candidates_for_puzzle(board, index))
        return [(v, 1 / len(options)) for v in options]


def test_skip_forced_preserves_full_path_and_counts_calls():
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))
    board = [-1 if v is None else v for v in record["puzzle"]["cells"]]
    model = Counter()
    result = search(board, model, beam_width=4, prune_contradictions=True)
    reference = Counter()
    unoptimized = search(
        board, reference, beam_width=4, prune_contradictions=True, skip_forced=False
    )
    assert result["board"] == unoptimized["board"]
    assert result["nodes_expanded"] == unoptimized["nodes_expanded"] == len(reference.calls)
    assert 0 < len(model.calls) == result["model_calls"] < len(reference.calls)
    assert result["forced_moves"] + result["model_calls"] == len(reference.calls)


def test_selector_does_not_double_call_and_summary_measures_actual_work(tmp_path):
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))
    model = Counter()
    report = write_solve_report(
        [record], model, tmp_path / "r.json", max_steps=1, cell_selector="top_confidence"
    )
    assert len(set(model.calls)) == len(model.calls) == report["total_model_calls"] > 1
    assert report["total_nodes_expanded"] == 1
    assert report["p95_solve_seconds"] == report["records"][0]["solve_seconds"]
    assert report["wall_seconds"] >= report["p95_solve_seconds"]


def test_network_free_baselines():
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))
    for strategy, policy in [("beam", "uniform"), ("beam", "lcv"), ("backtrack", "uniform")]:
        result = evaluate_record(record, policy, strategy=strategy, prune_contradictions=True)
        assert result["model_calls"] == 0
        assert result["nodes_expanded"] > 0


def test_lcv_preserves_more_options_for_other_blanks():
    record = list(load_jsonl("experiments/clean/demo.jsonl"))[1]
    board = [-1 if v is None else v for v in record["puzzle"]["cells"]]
    state, cell, first = search(board, "uniform")["branches"][0]
    other, index, least = search(board, "lcv")["branches"][0]
    assert (state, cell) == (other, index)

    def remaining_options(letter):
        child = state.copy()
        child[cell] = letter
        return sum(
            len(legal_candidates_for_puzzle(child, i)) for i, v in enumerate(child) if v == -1
        )

    assert remaining_options(least) > remaining_options(first)
    assert least == max(legal_candidates_for_puzzle(state, cell), key=remaining_options)


def test_neural_forced_move_shortcut_preserves_search_on_demo():
    import pytest

    pytest.importorskip("torch")
    from wordoku_ai.benchmark import load_manifest, verified
    from wordoku_ai.solve_eval import load_torch_predictor

    manifest = load_manifest()
    predictor = load_torch_predictor(verified(manifest["checkpoint"]), device_name="cpu")
    for record in load_jsonl(verified(manifest["demo"])):
        board = [-1 if v is None else v for v in record["puzzle"]["cells"]]
        optimized = search(board, predictor, beam_width=8, max_nodes=500)
        reference = search(board, predictor, beam_width=8, max_nodes=500, skip_forced=False)
        for field in ("board", "status", "branches", "nodes_expanded", "contradictions", "node_id"):
            assert optimized[field] == reference[field]
        assert optimized["model_calls"] + optimized["forced_moves"] == reference["model_calls"]


def test_prune_before_cut_uniform():
    check_prune_before_cut(26, "uniform", 2)


def test_prune_before_cut_neural():
    import pytest
    pytest.importorskip("torch")
    from wordoku_ai.solve_eval import load_torch_predictor
    predictor = load_torch_predictor("experiments/clean/augmented.pt", device_name="cpu")
    check_prune_before_cut(21, predictor, 8)


def check_prune_before_cut(number, predictor, width):
    record = next(r for r in load_jsonl("data/processed/clean/validation.jsonl")
                  if r["id"] == f"research-20261214-{number}")
    events = []
    result = evaluate_record(record, predictor, strategy="beam", beam_width=width,
                             max_nodes=500, prune_contradictions=True, on_event=events.append)
    assert result["solved"], (record["id"], result["status"])
    rejected = {e["node_id"] for e in events if e["type"] == "prune"}
    retained = {n for e in events if e["type"] == "retain" for n in e["ids"]}
    assert rejected and rejected.isdisjoint(retained)
    assert len(rejected) == result["contradictions"]
