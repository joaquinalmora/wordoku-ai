"""Tiny dependency-free classifier for first Wordoku value-prediction runs."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
import sys
from typing import Any

from wordoku_ai.data import VALID_VALUES
from wordoku_ai.split import load_examples


BOARD_STATE_FEATURES = 81 * 10
SELECTED_CELL_OFFSET = BOARD_STATE_FEATURES
ROW_OFFSET = SELECTED_CELL_OFFSET + 81
COL_OFFSET = ROW_OFFSET + 9
BOX_OFFSET = COL_OFFSET + 9
CANDIDATE_OFFSET = BOX_OFFSET + 9
FEATURE_COUNT = CANDIDATE_OFFSET + 9
CLASS_COUNT = 9


def feature_vector_from_example(example: dict[str, Any]) -> list[float]:
    """Encode an example into dense one-hot features for inspection/tests."""
    features = [0.0] * FEATURE_COUNT
    for index in active_feature_indices_from_example(example):
        features[index] = 1.0
    return features


def active_feature_indices_from_example(example: dict[str, Any]) -> list[int]:
    """Return sparse one-hot feature indices for efficient pure-Python SGD."""
    puzzle, cell_index = _puzzle_and_cell_index(example)
    row = cell_index // 9
    col = cell_index % 9
    box = (row // 3) * 3 + (col // 3)

    indices: list[int] = []
    for puzzle_index, value in enumerate(puzzle):
        state = 0 if value == -1 else value + 1
        indices.append(puzzle_index * 10 + state)

    indices.append(SELECTED_CELL_OFFSET + cell_index)
    indices.append(ROW_OFFSET + row)
    indices.append(COL_OFFSET + col)
    indices.append(BOX_OFFSET + box)
    indices.extend(CANDIDATE_OFFSET + candidate for candidate in legal_candidates_from_example(example))
    return indices


def legal_candidates_from_example(example: dict[str, Any]) -> set[int]:
    """Return row/column/box legal candidates for the selected blank cell."""
    puzzle, cell_index = _puzzle_and_cell_index(example)
    if puzzle[cell_index] != -1:
        return set()

    row = cell_index // 9
    col = cell_index % 9
    box_row = (row // 3) * 3
    box_col = (col // 3) * 3

    used = set()
    used.update(value for value in puzzle[row * 9 : row * 9 + 9] if value != -1)
    used.update(puzzle[r * 9 + col] for r in range(9) if puzzle[r * 9 + col] != -1)
    used.update(
        puzzle[r * 9 + c]
        for r in range(box_row, box_row + 3)
        for c in range(box_col, box_col + 3)
        if puzzle[r * 9 + c] != -1
    )
    return VALID_VALUES - used


def label_from_example(example: dict[str, Any]) -> int:
    """Return and validate the zero-based class label for an example."""
    label = example.get("label")
    if not isinstance(label, int) or isinstance(label, bool) or label not in VALID_VALUES:
        raise ValueError("example label must be an integer from 0 to 8")
    return label


class TinySoftmaxClassifier:
    """Small multiclass logistic-regression classifier trained with SGD."""

    def __init__(
        self,
        *,
        feature_count: int = FEATURE_COUNT,
        class_count: int = CLASS_COUNT,
        seed: int = 0,
    ) -> None:
        self.feature_count = feature_count
        self.class_count = class_count
        rng = random.Random(seed)
        self.weights = [
            [rng.uniform(-0.01, 0.01) for _ in range(feature_count)]
            for _ in range(class_count)
        ]
        self.bias = [0.0 for _ in range(class_count)]

    def fit(
        self,
        examples: list[dict[str, Any]],
        *,
        epochs: int = 25,
        learning_rate: float = 0.1,
        seed: int = 0,
    ) -> None:
        """Train with stochastic gradient descent."""
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not examples:
            raise ValueError("training examples must not be empty")

        training_rows = [
            (active_feature_indices_from_example(example), label_from_example(example))
            for example in examples
        ]
        rng = random.Random(seed)

        for _ in range(epochs):
            rng.shuffle(training_rows)
            for active_indices, label in training_rows:
                probabilities = self.predict_proba_from_indices(active_indices)
                for class_index, probability in enumerate(probabilities):
                    error = probability - (1.0 if class_index == label else 0.0)
                    if error == 0:
                        continue
                    weights = self.weights[class_index]
                    for feature_index in active_indices:
                        weights[feature_index] -= learning_rate * error
                    self.bias[class_index] -= learning_rate * error

    def predict(self, example: dict[str, Any]) -> int:
        """Predict the most likely zero-based value for one example."""
        probabilities = self.predict_proba_from_indices(active_feature_indices_from_example(example))
        candidates = legal_candidates_from_example(example)
        choices = candidates if candidates else range(self.class_count)
        return max(choices, key=lambda index: probabilities[index])

    def predict_proba_from_features(self, features: list[float]) -> list[float]:
        """Return softmax probabilities from an already-encoded feature vector."""
        if len(features) != self.feature_count:
            raise ValueError(f"expected {self.feature_count} features, got {len(features)}")

        logits = [
            sum(weight * feature for weight, feature in zip(weights, features)) + bias
            for weights, bias in zip(self.weights, self.bias)
        ]
        max_logit = max(logits)
        exp_values = [math.exp(logit - max_logit) for logit in logits]
        total = sum(exp_values)
        return [value / total for value in exp_values]

    def predict_proba_from_indices(self, active_indices: list[int]) -> list[float]:
        """Return softmax probabilities from sparse active feature indices."""
        logits = [
            sum(weights[index] for index in active_indices) + bias
            for weights, bias in zip(self.weights, self.bias)
        ]
        max_logit = max(logits)
        exp_values = [math.exp(logit - max_logit) for logit in logits]
        total = sum(exp_values)
        return [value / total for value in exp_values]

    def accuracy(self, examples: list[dict[str, Any]]) -> float:
        """Return classification accuracy for examples."""
        if not examples:
            return 0.0
        correct = sum(1 for example in examples if self.predict(example) == label_from_example(example))
        return correct / len(examples)

    def to_dict(self) -> dict[str, Any]:
        """Serialize model parameters to a JSON-compatible dictionary."""
        return {
            "model_type": "tiny_softmax_classifier",
            "feature_count": self.feature_count,
            "class_count": self.class_count,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TinySoftmaxClassifier":
        """Load model parameters from ``to_dict`` output."""
        model = cls(
            feature_count=payload["feature_count"],
            class_count=payload["class_count"],
            seed=0,
        )
        model.weights = payload["weights"]
        model.bias = payload["bias"]
        return model


def _puzzle_and_cell_index(example: dict[str, Any]) -> tuple[list[int], int]:
    puzzle = example.get("puzzle")
    cell_index = example.get("cell_index")
    if not isinstance(puzzle, list) or len(puzzle) != 81:
        raise ValueError("example puzzle must be a list of 81 values")
    for index, value in enumerate(puzzle):
        if value == -1:
            continue
        if not isinstance(value, int) or isinstance(value, bool) or value not in VALID_VALUES:
            raise ValueError(f"example puzzle[{index}] must be -1 or 0...8")
    if not isinstance(cell_index, int) or isinstance(cell_index, bool) or not 0 <= cell_index < 81:
        raise ValueError("example cell_index must be an integer from 0 to 80")
    return puzzle, cell_index


def candidate_random_expected_accuracy(examples: list[dict[str, Any]]) -> float:
    """Return expected accuracy from choosing uniformly among legal candidates."""
    if not examples:
        return 0.0

    total = 0.0
    for example in examples:
        label = label_from_example(example)
        candidates = legal_candidates_from_example(example)
        if label in candidates and candidates:
            total += 1 / len(candidates)
    return total / len(examples)


def single_candidate_rate(examples: list[dict[str, Any]]) -> float:
    """Return the share of examples with exactly one legal candidate."""
    if not examples:
        return 0.0
    return sum(1 for example in examples if len(legal_candidates_from_example(example)) == 1) / len(examples)


def train_from_splits(
    splits_dir: str | Path,
    *,
    model_path: str | Path,
    epochs: int = 25,
    learning_rate: float = 0.1,
    seed: int = 0,
) -> dict[str, Any]:
    """Train the tiny classifier from train/val/test split files."""
    splits_dir = Path(splits_dir)
    model_path = Path(model_path)
    split_examples = {
        split_name: load_examples(splits_dir / f"{split_name}.jsonl")
        for split_name in ("train", "val", "test")
    }

    model = TinySoftmaxClassifier(seed=seed)
    model.fit(split_examples["train"], epochs=epochs, learning_rate=learning_rate, seed=seed)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(model.to_dict()), encoding="utf-8")

    return {
        "splits_dir": str(splits_dir),
        "model_path": str(model_path),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "seed": seed,
        "counts": {
            split_name: len(examples) for split_name, examples in split_examples.items()
        },
        "accuracy": {
            split_name: model.accuracy(examples)
            for split_name, examples in split_examples.items()
        },
        "candidate_random_expected_accuracy": {
            split_name: candidate_random_expected_accuracy(examples)
            for split_name, examples in split_examples.items()
        },
        "single_candidate_rate": {
            split_name: single_candidate_rate(examples)
            for split_name, examples in split_examples.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a tiny dependency-free Wordoku value classifier."
    )
    parser.add_argument("splits_dir", help="Directory containing train/val/test JSONL files")
    parser.add_argument(
        "--model-path",
        default="experiments/tiny_softmax_model.json",
        help="Path to write model JSON; default: experiments/tiny_softmax_model.json",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        summary = train_from_splits(
            args.splits_dir,
            model_path=args.model_path,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
