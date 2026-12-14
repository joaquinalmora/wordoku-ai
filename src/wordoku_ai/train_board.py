"""Board-aware PyTorch CNN trainer for Wordoku value prediction."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

from wordoku_ai.train import (
    label_from_example,
    legal_candidates_from_example,
)
from wordoku_ai.split import load_examples
from wordoku_ai.search import legal_candidates_for_puzzle
from wordoku_ai.train_torch import (
    fit_supervised,
    CLASS_COUNT,
    _mask_illegal_logits,
    _require_torch,
    _resolve_device,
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
        self.torch, _, _, _ = _require_torch()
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


def build_board_model(*, hidden_size: int = 64):
    torch, nn, _, _ = _require_torch()

    class BoardCNN(nn.Module):
        def __init__(self):
            super().__init__()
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

        def forward(self, boards, cell_indices):
            features = self.conv(boards)
            batch_size = features.shape[0]
            spatial = features.permute(0, 2, 3, 1).reshape(batch_size, 81, -1)
            selected = spatial[torch.arange(batch_size, device=boards.device), cell_indices]
            return self.head(torch.cat([selected, features.mean(dim=(2, 3))], dim=1))

    return BoardCNN()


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

    def rank_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_index: int,
    ) -> list[tuple[int, float]]:
        candidates = legal_candidates_for_puzzle(puzzle, cell_index)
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
    """Train a board-aware CNN from train/val split files."""
    torch, nn, DataLoader, _ = _require_torch()
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if hidden_size < 1:
        raise ValueError("hidden_size must be at least 1")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    return fit_supervised(
        splits_dir,
        model_path=model_path,
        run_log_path=run_log_path,
        live_report_path=live_report_path,
        epochs=epochs,
        batch_size=batch_size,
        hidden_size=hidden_size,
        learning_rate=learning_rate,
        device_name=device_name,
        seed=seed,
        dataset_type=BoardWordokuDataset,
        build=build_board_model,
        metadata=dict(model_type="torch_board_cnn", board_channels=BOARD_CHANNELS),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a small board-aware CNN for Wordoku value prediction."
    )
    parser.add_argument("splits_dir", help="Directory containing train/val JSONL files")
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
