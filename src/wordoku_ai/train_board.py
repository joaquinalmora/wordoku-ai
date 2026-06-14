"""Board-aware PyTorch CNN trainer for Wordoku value prediction."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

from wordoku_ai.train import (
    candidate_random_expected_accuracy,
    label_from_example,
    legal_candidates_from_example,
    single_candidate_rate,
)
from wordoku_ai.split import load_examples
from wordoku_ai.train_torch import (
    CLASS_COUNT,
    _mask_illegal_logits,
    _require_torch,
    _resolve_device,
    _write_live_report,
    _write_run_log,
)


BOARD_CHANNELS = 12


def board_tensor_from_example(example: dict[str, Any]):
    """Encode one example as a 12x9x9 board tensor.

    Channels:
    - 0: blank cells
    - 1...9: zero-based value plus one
    - 10: selected cell
    - 11: original givens mask
    """
    torch, _, _, _ = _require_torch()
    puzzle = example.get("puzzle")
    cell_index = example.get("cell_index")
    givens_mask = example.get("givens_mask", [0] * 81)
    if not isinstance(puzzle, list) or len(puzzle) != 81:
        raise ValueError("example puzzle must be a list of 81 values")
    if not isinstance(givens_mask, list) or len(givens_mask) != 81:
        raise ValueError("example givens_mask must be a list of 81 values")
    if not isinstance(cell_index, int) or isinstance(cell_index, bool) or not 0 <= cell_index < 81:
        raise ValueError("example cell_index must be an integer from 0 to 80")

    tensor = torch.zeros((BOARD_CHANNELS, 9, 9), dtype=torch.float32)
    for index, value in enumerate(puzzle):
        row = index // 9
        col = index % 9
        if value == -1:
            tensor[0, row, col] = 1.0
        elif isinstance(value, int) and not isinstance(value, bool) and 0 <= value < CLASS_COUNT:
            tensor[value + 1, row, col] = 1.0
        else:
            raise ValueError(f"example puzzle[{index}] must be -1 or 0...8")
        if givens_mask[index]:
            tensor[11, row, col] = 1.0
    tensor[10, cell_index // 9, cell_index % 9] = 1.0
    return tensor


class BoardWordokuDataset:
    """Torch-compatible dataset for board-aware value prediction."""

    def __init__(self, path: str | Path) -> None:
        self.torch, _, _, Dataset = _require_torch()

        class _Dataset(Dataset):
            pass

        self._dataset_base = _Dataset
        self.examples = load_examples(path)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        example = self.examples[index]
        board = board_tensor_from_example(example)
        cell_index = self.torch.tensor(int(example["cell_index"]), dtype=self.torch.long)
        label = self.torch.tensor(label_from_example(example), dtype=self.torch.long)
        candidate_mask = self.torch.zeros(CLASS_COUNT, dtype=self.torch.bool)
        candidates = legal_candidates_from_example(example)
        if not candidates:
            candidates = set(range(CLASS_COUNT))
        for candidate in candidates:
            candidate_mask[candidate] = True
        return board, cell_index, label, candidate_mask


class BoardCNN:
    """Small convolutional model that predicts a value for one selected cell."""

    def __init__(self, *, hidden_size: int = 64) -> None:
        _, nn, _, _ = _require_torch()
        self.nn = nn
        self.module = nn.Module()
        self.conv = nn.Sequential(
            nn.Conv2d(BOARD_CHANNELS, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, CLASS_COUNT),
        )

    def to_module(self):
        _, nn, _, _ = _require_torch()

        class _Model(nn.Module):
            def __init__(self, outer: BoardCNN) -> None:
                super().__init__()
                self.conv = outer.conv
                self.head = outer.head

            def forward(self, boards, cell_indices):
                features = self.conv(boards)
                batch_size = features.shape[0]
                spatial = features.permute(0, 2, 3, 1).reshape(batch_size, 81, -1)
                selected = spatial[
                    self._batch_indices(batch_size, boards.device),
                    cell_indices,
                ]
                pooled = features.mean(dim=(2, 3))
                return self.head(self._cat(selected, pooled))

            def _batch_indices(self, batch_size: int, device):
                torch, _, _, _ = _require_torch()
                return torch.arange(batch_size, device=device)

            def _cat(self, selected, pooled):
                torch, _, _, _ = _require_torch()
                return torch.cat([selected, pooled], dim=1)

        return _Model(self)


def build_board_model(*, hidden_size: int = 64):
    """Create the board-aware CNN model."""
    return BoardCNN(hidden_size=hidden_size).to_module()


class TorchBoardPredictor:
    """Value predictor backed by a trained board-aware CNN checkpoint."""

    def __init__(self, model_path: str | Path, *, device_name: str = "auto") -> None:
        torch, _, _, _ = _require_torch()
        self.torch = torch
        self.device = _resolve_device(torch, device_name)
        checkpoint = torch.load(model_path, map_location=self.device)
        if checkpoint.get("model_type") != "torch_board_cnn":
            raise ValueError("checkpoint model_type must be torch_board_cnn")
        hidden_size = checkpoint["hidden_size"]
        self.model = build_board_model(hidden_size=hidden_size).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_indices: list[int],
    ) -> dict[int, int]:
        if not cell_indices:
            return {}
        rankings = {
            cell_index: self.rank_values(record, puzzle, cell_index)
            for cell_index in cell_indices
        }
        return {
            cell_index: ranking[0][0]
            for cell_index, ranking in rankings.items()
            if ranking
        }

    def rank_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_index: int,
    ) -> list[tuple[int, float]]:
        candidates = _legal_candidates_for_state(puzzle, cell_index)
        if not candidates:
            return []
        example = {
            "puzzle_id": record["id"],
            "puzzle": puzzle,
            "givens_mask": record["puzzle"]["givensMask"],
            "cell_index": cell_index,
        }
        mask = [False] * CLASS_COUNT
        for candidate in candidates:
            mask[candidate] = True

        with self.torch.no_grad():
            board_tensor = board_tensor_from_example(example).unsqueeze(0).to(self.device)
            cell_tensor = self.torch.tensor([cell_index], dtype=self.torch.long, device=self.device)
            mask_tensor = self.torch.tensor([mask], dtype=self.torch.bool, device=self.device)
            logits = _mask_illegal_logits(self.model(board_tensor, cell_tensor), mask_tensor)
            probabilities = self.torch.softmax(logits, dim=1)[0].cpu().tolist()

        return sorted(
            ((candidate, float(probabilities[candidate])) for candidate in candidates),
            key=lambda item: (-item[1], item[0]),
        )


def train_board_from_splits(
    splits_dir: str | Path,
    *,
    model_path: str | Path,
    run_log_path: str | Path | None = None,
    live_report_path: str | Path | None = None,
    epochs: int = 10,
    batch_size: int = 256,
    hidden_size: int = 64,
    learning_rate: float = 1e-3,
    device_name: str = "auto",
    seed: int = 0,
) -> dict[str, Any]:
    """Train a board-aware CNN from train/val/test split files."""
    torch, nn, DataLoader, _ = _require_torch()
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if hidden_size < 1:
        raise ValueError("hidden_size must be at least 1")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    random.seed(seed)
    torch.manual_seed(seed)
    device = _resolve_device(torch, device_name)
    splits_dir = Path(splits_dir)
    model_path = Path(model_path)
    run_log_path = Path(run_log_path) if run_log_path is not None else _default_run_log_path(model_path)
    live_report_path = Path(live_report_path) if live_report_path is not None else None

    datasets = {
        split_name: BoardWordokuDataset(splits_dir / f"{split_name}.jsonl")
        for split_name in ("train", "val", "test")
    }
    if len(datasets["train"]) == 0:
        raise ValueError("training examples must not be empty")

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    model = build_board_model(hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []
    val_accuracies: list[float] = []
    epoch_history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_val_accuracy = -1.0
    best_state_dict = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }

    training_started_at = time.perf_counter()
    for epoch_index in range(epochs):
        epoch_started_at = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_examples = 0
        for boards, cell_indices, labels, candidate_masks in train_loader:
            boards = boards.to(device)
            cell_indices = cell_indices.to(device)
            labels = labels.to(device)
            candidate_masks = candidate_masks.to(device)

            optimizer.zero_grad()
            logits = model(boards, cell_indices)
            masked_logits = _mask_illegal_logits(logits, candidate_masks)
            loss = criterion(masked_logits, labels)
            loss.backward()
            optimizer.step()

            batch_size_seen = labels.shape[0]
            total_loss += float(loss.detach().cpu()) * batch_size_seen
            total_examples += batch_size_seen

        losses.append(total_loss / total_examples)
        val_accuracy = _accuracy(model, datasets["val"], batch_size=batch_size, device=device)
        val_accuracies.append(val_accuracy)
        train_seconds = time.perf_counter() - epoch_started_at
        epoch_history.append(
            {
                "epoch": epoch_index + 1,
                "train_loss": losses[-1],
                "val_accuracy": val_accuracy,
                "train_seconds": train_seconds,
                "examples_per_second": total_examples / train_seconds if train_seconds > 0 else 0.0,
            }
        )
        if val_accuracy > best_val_accuracy:
            best_epoch = epoch_index + 1
            best_val_accuracy = val_accuracy
            best_state_dict = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        partial_summary = _summary(
            splits_dir=splits_dir,
            model_path=model_path,
            run_log_path=run_log_path,
            live_report_path=live_report_path,
            epochs=epochs,
            completed_epochs=epoch_index + 1,
            status="running",
            best_epoch=best_epoch,
            best_val_accuracy=best_val_accuracy,
            batch_size=batch_size,
            hidden_size=hidden_size,
            learning_rate=learning_rate,
            seed=seed,
            device=device,
            total_train_seconds=time.perf_counter() - training_started_at,
            train_count=len(datasets["train"]),
            counts={split_name: len(dataset) for split_name, dataset in datasets.items()},
            losses=losses,
            val_accuracies=val_accuracies,
            epoch_history=epoch_history,
        )
        _write_run_log(run_log_path, partial_summary)
        _write_live_report(run_log_path.parent, live_report_path)

    model.load_state_dict(best_state_dict)
    total_train_seconds = time.perf_counter() - training_started_at

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "torch_board_cnn",
            "board_channels": BOARD_CHANNELS,
            "class_count": CLASS_COUNT,
            "hidden_size": hidden_size,
            "state_dict": model.state_dict(),
        },
        model_path,
    )

    split_examples = {split_name: dataset.examples for split_name, dataset in datasets.items()}
    summary = _summary(
        splits_dir=splits_dir,
        model_path=model_path,
        run_log_path=run_log_path,
        live_report_path=live_report_path,
        epochs=epochs,
        completed_epochs=epochs,
        status="complete",
        best_epoch=best_epoch,
        best_val_accuracy=best_val_accuracy,
        batch_size=batch_size,
        hidden_size=hidden_size,
        learning_rate=learning_rate,
        seed=seed,
        device=device,
        total_train_seconds=total_train_seconds,
        train_count=len(datasets["train"]),
        counts={split_name: len(dataset) for split_name, dataset in datasets.items()},
        losses=losses,
        val_accuracies=val_accuracies,
        epoch_history=epoch_history,
        accuracy={
            split_name: _accuracy(model, dataset, batch_size=batch_size, device=device)
            for split_name, dataset in datasets.items()
        },
        candidate_random_expected_accuracy={
            split_name: candidate_random_expected_accuracy(examples)
            for split_name, examples in split_examples.items()
        },
        single_candidate_rate={
            split_name: single_candidate_rate(examples)
            for split_name, examples in split_examples.items()
        },
    )
    _write_run_log(run_log_path, summary)
    _write_live_report(run_log_path.parent, live_report_path)
    return summary


def _accuracy(model, dataset: BoardWordokuDataset, *, batch_size: int, device) -> float:
    torch, _, DataLoader, _ = _require_torch()
    if len(dataset) == 0:
        return 0.0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for boards, cell_indices, labels, candidate_masks in loader:
            boards = boards.to(device)
            cell_indices = cell_indices.to(device)
            labels = labels.to(device)
            candidate_masks = candidate_masks.to(device)
            logits = _mask_illegal_logits(model(boards, cell_indices), candidate_masks)
            predictions = logits.argmax(dim=1)
            correct += int((predictions == labels).sum().cpu())
            total += int(labels.shape[0])
    return correct / total


def _summary(
    *,
    splits_dir: Path,
    model_path: Path,
    run_log_path: Path,
    live_report_path: Path | None,
    epochs: int,
    completed_epochs: int,
    status: str,
    best_epoch: int,
    best_val_accuracy: float,
    batch_size: int,
    hidden_size: int,
    learning_rate: float,
    seed: int,
    device,
    total_train_seconds: float,
    train_count: int,
    counts: dict[str, int],
    losses: list[float],
    val_accuracies: list[float],
    epoch_history: list[dict[str, float | int]],
    accuracy: dict[str, float] | None = None,
    candidate_random_expected_accuracy: dict[str, float] | None = None,
    single_candidate_rate: dict[str, float] | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "model_type": "torch_board_cnn",
        "status": status,
        "completed_epochs": completed_epochs,
        "splits_dir": str(splits_dir),
        "model_path": str(model_path),
        "run_log_path": str(run_log_path),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "batch_size": batch_size,
        "hidden_size": hidden_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "device": str(device),
        "total_train_seconds": total_train_seconds,
        "examples_per_second": (
            train_count * completed_epochs / total_train_seconds
            if total_train_seconds > 0
            else 0.0
        ),
        "counts": counts,
        "loss": {
            "train": losses[-1] if losses else None,
            "train_by_epoch": losses,
        },
        "accuracy_by_epoch": {
            "val": val_accuracies,
        },
        "epoch_history": epoch_history,
    }
    if live_report_path is not None:
        summary["live_report_path"] = str(live_report_path)
    if accuracy is not None:
        summary["accuracy"] = accuracy
    if candidate_random_expected_accuracy is not None:
        summary["candidate_random_expected_accuracy"] = candidate_random_expected_accuracy
    if single_candidate_rate is not None:
        summary["single_candidate_rate"] = single_candidate_rate
    return summary


def _default_run_log_path(model_path: Path) -> Path:
    return Path("experiments") / "runs" / f"{model_path.stem}_run.json"


def _legal_candidates_for_state(puzzle: list[int], cell_index: int) -> set[int]:
    return legal_candidates_from_example(
        {
            "puzzle_id": "state",
            "puzzle": puzzle,
            "cell_index": cell_index,
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a small board-aware CNN for Wordoku value prediction."
    )
    parser.add_argument("splits_dir", help="Directory containing train/val/test JSONL files")
    parser.add_argument(
        "--model-path",
        default="experiments/torch_board_cnn_model.pt",
        help="Path to write model checkpoint; default: experiments/torch_board_cnn_model.pt",
    )
    parser.add_argument(
        "--run-log-path",
        default=None,
        help="Path to write structured run JSON; default: experiments/runs/<model>_run.json",
    )
    parser.add_argument(
        "--live-report-path",
        default=None,
        help="Optional HTML report to refresh after each epoch",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        if importlib.util.find_spec("torch") is None:
            raise ModuleNotFoundError(
                "PyTorch is not installed. Install with `python3 -m pip install -e '.[torch]'`."
            )
        summary = train_board_from_splits(
            args.splits_dir,
            model_path=args.model_path,
            run_log_path=args.run_log_path,
            live_report_path=args.live_report_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            hidden_size=args.hidden_size,
            learning_rate=args.learning_rate,
            device_name=args.device,
            seed=args.seed,
        )
    except (OSError, ValueError, ModuleNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
