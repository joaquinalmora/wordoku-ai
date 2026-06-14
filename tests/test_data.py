import pytest

from wordoku_ai.data import board_to_tensor_like, load_jsonl, validate_dataset, validate_record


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
