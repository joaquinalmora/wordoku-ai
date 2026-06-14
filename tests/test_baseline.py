from wordoku_ai.baseline import (
    evaluate_baseline,
    legal_candidates,
    random_legal_candidate_baseline,
)
from wordoku_ai.data import load_jsonl


def test_legal_candidates_returns_row_column_and_box_allowed_values() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    assert legal_candidates(record, 1) == {1, 2}


def test_legal_candidates_rejects_given_or_out_of_range_cells() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    assert legal_candidates(record, 0) == set()
    assert legal_candidates(record, -1) == set()
    assert legal_candidates(record, 81) == set()


def test_evaluate_baseline_counts_exact_legal_move() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    def exact_move(_record: dict) -> dict[str, int]:
        return {"cell_index": 1, "value": 1}

    metrics = evaluate_baseline([record], exact_move, trials=3)

    assert metrics == {
        "baseline": "exact_move",
        "record_count": 1,
        "trials_per_record": 3,
        "total_predictions": 3,
        "cell_accuracy": 1.0,
        "value_accuracy": 1.0,
        "exact_move_accuracy": 1.0,
        "invalid_move_rate": 0.0,
    }


def test_evaluate_baseline_counts_illegal_solution_value() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    def illegal_solution_value(_record: dict) -> dict[str, int]:
        return {"cell_index": 1, "value": 7}

    metrics = evaluate_baseline([record], illegal_solution_value, trials=2)

    assert metrics["cell_accuracy"] == 1.0
    assert metrics["value_accuracy"] == 0.0
    assert metrics["exact_move_accuracy"] == 0.0
    assert metrics["invalid_move_rate"] == 1.0


def test_random_legal_candidate_baseline_produces_legal_blank_move() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    move = random_legal_candidate_baseline(record)

    assert move is not None
    assert move["value"] in legal_candidates(record, move["cell_index"])
