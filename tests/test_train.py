import json

from wordoku_ai.preprocess import preprocess_jsonl
from wordoku_ai.split import write_splits
from wordoku_ai.train import (
    FEATURE_COUNT,
    TinySoftmaxClassifier,
    candidate_random_expected_accuracy,
    feature_vector_from_example,
    legal_candidates_from_example,
    main,
    single_candidate_rate,
    train_from_splits,
)


def _blank_example(cell_index: int, label: int) -> dict:
    return {
        "puzzle_id": f"synthetic-{cell_index}-{label}",
        "word": "SYNTHETIC",
        "difficulty": "unit",
        "cell_index": cell_index,
        "puzzle": [-1] * 81,
        "givens_mask": [0] * 81,
        "label": label,
    }


def test_feature_vector_from_example_encodes_puzzle_and_selected_cell() -> None:
    example = _blank_example(cell_index=5, label=3)
    example["puzzle"][0] = 0
    example["puzzle"][1] = 8

    features = feature_vector_from_example(example)

    assert len(features) == FEATURE_COUNT
    assert features[1] == 1.0
    assert features[19] == 1.0
    assert features[20] == 1.0
    assert features[810 + 5] == 1.0
    assert features[891] == 1.0
    assert features[900 + 5] == 1.0
    assert features[909 + 1] == 1.0
    assert features[918] == 0.0
    assert features[918 + 8] == 0.0
    assert sum(features[918:927]) == 7.0


def test_legal_candidates_from_example_uses_selected_cell_constraints() -> None:
    example = _blank_example(cell_index=8, label=8)
    example["puzzle"][:8] = list(range(8))

    assert legal_candidates_from_example(example) == {8}


def test_tiny_softmax_classifier_predicts_only_legal_candidates() -> None:
    example = _blank_example(cell_index=8, label=8)
    example["puzzle"][:8] = list(range(8))
    model = TinySoftmaxClassifier(seed=0)
    model.bias[0] = 100.0
    model.bias[8] = 1.0

    assert model.predict(example) == 8


def test_candidate_baseline_metrics_use_legal_candidate_counts() -> None:
    one_candidate = _blank_example(cell_index=8, label=8)
    one_candidate["puzzle"][:8] = list(range(8))
    nine_candidates = _blank_example(cell_index=0, label=0)

    examples = [one_candidate, nine_candidates]

    assert candidate_random_expected_accuracy(examples) == (1.0 + 1 / 9) / 2
    assert single_candidate_rate(examples) == 0.5


def test_tiny_softmax_classifier_learns_simple_cell_index_rule() -> None:
    train_examples = [
        _blank_example(cell_index=0, label=3),
        _blank_example(cell_index=0, label=3),
        _blank_example(cell_index=1, label=4),
        _blank_example(cell_index=1, label=4),
    ]
    model = TinySoftmaxClassifier(seed=0)

    model.fit(train_examples, epochs=80, learning_rate=0.5, seed=0)

    assert model.predict(_blank_example(cell_index=0, label=3)) == 3
    assert model.predict(_blank_example(cell_index=1, label=4)) == 4


def test_train_from_splits_writes_model_and_returns_metrics(tmp_path) -> None:
    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "tiny_model.json"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    summary = train_from_splits(
        splits_dir,
        model_path=model_path,
        epochs=2,
        learning_rate=0.05,
        seed=0,
    )

    model_json = json.loads(model_path.read_text(encoding="utf-8"))
    assert summary["model_path"] == str(model_path)
    assert summary["epochs"] == 2
    assert summary["learning_rate"] == 0.05
    assert summary["counts"] == {"train": 90, "val": 48, "test": 42}
    assert set(summary["accuracy"]) == {"train", "val", "test"}
    assert set(summary["candidate_random_expected_accuracy"]) == {"train", "val", "test"}
    assert set(summary["single_candidate_rate"]) == {"train", "val", "test"}
    assert model_json["feature_count"] == FEATURE_COUNT
    assert model_json["class_count"] == 9


def test_main_trains_model_and_prints_summary(tmp_path, capsys) -> None:
    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "tiny_model.json"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    exit_code = main(
        [
            str(splits_dir),
            "--model-path",
            str(model_path),
            "--epochs",
            "2",
            "--learning-rate",
            "0.05",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out)["model_path"] == str(model_path)
    assert model_path.exists()
