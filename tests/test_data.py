import pytest

from wordoku_ai.data import board_to_tensor_like, load_jsonl, normalize_record, validate_dataset, validate_record


def test_sample_dataset_is_valid() -> None:
    records = list(load_jsonl("data/raw/sample_levels.jsonl"))

    assert len(records) == 4
    assert validate_dataset(records) == []


def test_board_to_tensor_like_encodes_blanks_and_keeps_zero_based_values() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))

    tensor_like = board_to_tensor_like(record)

    assert set(tensor_like) == {"puzzle", "givens_mask", "solution"}
    assert len(tensor_like["puzzle"]) == 9
    assert all(len(row) == 9 for row in tensor_like["puzzle"])
    assert tensor_like["puzzle"][0][:4] == [0, -1, -1, 3]
    assert tensor_like["givens_mask"][0][:4] == [1, 0, 0, 1]
    assert tensor_like["solution"][0][:4] == [0, 1, 2, 3]


def test_validate_record_rejects_given_count_mismatch() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))
    record["puzzle"]["givenCount"] += 1

    errors = validate_record(record)

    assert "puzzle.givenCount 34 does not match mask sum 33" in errors


def test_normalize_record_accepts_flat_production_export_schema() -> None:
    record = {
        "schemaVersion": "wordoku-production-dataset-v1",
        "id": "production-smoke-en-easy-0001",
        "source": "wordoku-ios-production-exporter",
        "language": "en",
        "locale": "en_US",
        "difficulty": "easy",
        "word": "CAMPFIRES",
        "displayWord": "CAMPFIRES",
        "alphabet": list("CAMPFIRES"),
        "puzzleCells": [0, None, -1, 3] + [None] * 77,
        "puzzleLetters": [],
        "givens": [True, False, False, True] + [False] * 77,
        "solutionCells": [0, 1, 2, 3] + [4] * 77,
        "solutionLetters": [],
        "metadata": {"targetGivens": 34},
        "validation": {"valid": True, "uniqueSolution": True},
    }

    normalized = normalize_record(record)

    assert validate_record(record) == []
    assert normalized["generation"] == {
        "source": "wordoku-ios-production-exporter",
        "metadata": {"targetGivens": 34},
    }
    assert normalized["puzzle"]["cells"][:4] == [0, None, None, 3]
    assert normalized["puzzle"]["givensMask"][:4] == [1, 0, 0, 1]
    assert normalized["puzzle"]["givenCount"] == 2
    assert normalized["solution"]["cells"][:4] == [0, 1, 2, 3]
    assert normalized["export"]["language"] == "en"
    assert normalized["export"]["displayWord"] == "CAMPFIRES"


def test_normalize_record_accepts_sparse_flat_production_givens() -> None:
    record = {
        "schemaVersion": "wordoku-production-dataset-v1",
        "id": "production-smoke-en-easy-0001",
        "source": "wordoku-ios-production-exporter",
        "language": "en",
        "locale": "en_US",
        "difficulty": "easy",
        "word": "CAMPFIRES",
        "displayWord": "CAMPFIRES",
        "alphabet": list("CAMPFIRES"),
        "puzzleCells": [0, None, None, 3] + [None] * 77,
        "puzzleLetters": [],
        "givens": [
            {"row": 0, "col": 0, "index": 0, "letter": "C", "value": 0},
            {"row": 0, "col": 3, "index": 3, "letter": "P", "value": 3},
        ],
        "solutionCells": [0, 1, 2, 3] + [4] * 77,
        "solutionLetters": [],
        "metadata": {"givenCount": 2},
        "validation": {"uniquelySolvable": True},
    }

    normalized = normalize_record(record)

    assert validate_record(record) == []
    assert normalized["puzzle"]["givensMask"][:4] == [1, 0, 0, 1]
    assert normalized["puzzle"]["givenCount"] == 2


def test_validate_dataset_rejects_duplicate_ids() -> None:
    records = list(load_jsonl("data/raw/sample_levels.jsonl"))
    records[1]["id"] = records[0]["id"]

    errors = validate_dataset(records)

    assert "record 2 (sample-001): duplicate id" in errors


def test_board_to_tensor_like_rejects_invalid_records() -> None:
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))
    record["puzzle"]["cells"][0] = None

    with pytest.raises(ValueError, match="mask marks a given"):
        board_to_tensor_like(record)
