"""Constraint-graph PyTorch trainer for Wordoku value prediction."""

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
from wordoku_ai.search import PEERS
from wordoku_ai.train_torch import (
    fit_supervised,
    CLASS_COUNT,
    _mask_illegal_logits,
    _require_torch,
    _resolve_device,
)


CELL_FEATURES = 11


def peer_adjacency():
    """Return normalized 81x81 row/column/box peer adjacency."""
    torch, _, _, _ = _require_torch()
    adjacency = torch.zeros((81, 81), dtype=torch.float32)
    for source, peers in enumerate(PEERS):
        for peer in peers:
            adjacency[source, peer] = 1.0 / len(peers)
    return adjacency


def cell_features_from_example(example: dict[str, Any]):
    """Encode puzzle cells as 81 nodes with blank/value/given features."""
    torch, _, _, _ = _require_torch()
    puzzle = example.get("puzzle")
    givens_mask = example.get("givens_mask", [0] * 81)
    if not isinstance(puzzle, list) or len(puzzle) != 81:
        raise ValueError("example puzzle must be a list of 81 values")
    if not isinstance(givens_mask, list) or len(givens_mask) != 81:
        raise ValueError("example givens_mask must be a list of 81 values")

    features = torch.zeros((81, CELL_FEATURES), dtype=torch.float32)
    for index, value in enumerate(puzzle):
        if value == -1:
            features[index, 0] = 1.0
        elif isinstance(value, int) and not isinstance(value, bool) and 0 <= value < CLASS_COUNT:
            features[index, value + 1] = 1.0
        else:
            raise ValueError(f"example puzzle[{index}] must be -1 or 0...8")
        if givens_mask[index]:
            features[index, 10] = 1.0
    return features


class GraphWordokuDataset:
    """Torch-compatible dataset for constraint-graph value prediction."""

    def __init__(self, path: str | Path) -> None:
        self.torch, _, _, _ = _require_torch()
        self.examples = load_examples(path)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        example = self.examples[index]
        nodes = cell_features_from_example(example)
        cell_index = self.torch.tensor(int(example["cell_index"]), dtype=self.torch.long)
        label = self.torch.tensor(label_from_example(example), dtype=self.torch.long)
        candidate_mask = self.torch.zeros(CLASS_COUNT, dtype=self.torch.bool)
        candidates = legal_candidates_from_example(example)
        if not candidates:
            candidates = set(range(CLASS_COUNT))
        for candidate in candidates:
            candidate_mask[candidate] = True
        return nodes, cell_index, label, candidate_mask


def build_graph_model(*, hidden_size: int = 64, message_steps: int = 2):
    """Create a tiny constraint-graph message passing model."""
    torch, nn, _, _ = _require_torch()
    if message_steps < 1:
        raise ValueError("message_steps must be at least 1")
    adjacency = peer_adjacency()

    class GraphModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("adjacency", adjacency)
            self.input_layer = nn.Linear(CELL_FEATURES, hidden_size)
            self.message_layers = nn.ModuleList(
                nn.Linear(hidden_size * 2, hidden_size) for _ in range(message_steps)
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, CLASS_COUNT),
            )

        def forward(self, nodes, cell_indices):
            hidden = torch.relu(self.input_layer(nodes))
            for layer in self.message_layers:
                peers = torch.einsum("ij,bjh->bih", self.adjacency, hidden)
                hidden = torch.relu(layer(torch.cat([hidden, peers], dim=2)))
            batch_size = hidden.shape[0]
            selected = hidden[torch.arange(batch_size, device=nodes.device), cell_indices]
            pooled = hidden.mean(dim=1)
            return self.head(torch.cat([selected, pooled], dim=1))

    return GraphModel()


class TorchGraphPredictor:
    """Value predictor backed by a trained constraint-graph checkpoint."""

    def __init__(self, model_path: str | Path, *, device_name: str = "auto") -> None:
        torch, _, _, _ = _require_torch()
        self.torch = torch
        self.device = _resolve_device(torch, device_name)
        checkpoint = torch.load(model_path, map_location=self.device)
        if checkpoint.get("model_type") != "torch_constraint_graph":
            raise ValueError("checkpoint model_type must be torch_constraint_graph")
        self.model = build_graph_model(
            hidden_size=checkpoint["hidden_size"],
            message_steps=checkpoint["message_steps"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def rank_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_index: int,
    ) -> list[tuple[int, float]]:
        candidates = legal_candidates_from_example(
            {"puzzle_id": record["id"], "puzzle": puzzle, "cell_index": cell_index}
        )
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
            nodes = cell_features_from_example(example).unsqueeze(0).to(self.device)
            cell_tensor = self.torch.tensor([cell_index], dtype=self.torch.long, device=self.device)
            mask_tensor = self.torch.tensor([mask], dtype=self.torch.bool, device=self.device)
            logits = _mask_illegal_logits(self.model(nodes, cell_tensor), mask_tensor)
            probabilities = self.torch.softmax(logits, dim=1)[0].cpu().tolist()
        return sorted(
            ((candidate, float(probabilities[candidate])) for candidate in candidates),
            key=lambda item: (-item[1], item[0]),
        )


def train_graph_from_splits(
    splits_dir: str | Path,
    *,
    model_path: str | Path,
    run_log_path: str | Path | None = None,
    live_report_path: str | Path | None = None,
    epochs: int = 10,
    batch_size: int = 256,
    hidden_size: int = 64,
    message_steps: int = 2,
    learning_rate: float = 1e-3,
    device_name: str = "auto",
    seed: int = 0,
) -> dict[str, Any]:
    """Train a constraint-graph model from train/val split files."""
    torch, nn, DataLoader, _ = _require_torch()
    if epochs < 1 or batch_size < 1 or hidden_size < 1 or message_steps < 1:
        raise ValueError("epochs, batch_size, hidden_size, and message_steps must be positive")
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
        dataset_type=GraphWordokuDataset,
        build=build_graph_model,
        message_steps=message_steps,
        metadata=dict(model_type="torch_constraint_graph", cell_features=CELL_FEATURES),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a constraint-graph Wordoku model.")
    parser.add_argument("splits_dir")
    parser.add_argument("--model-path", default="experiments/torch_constraint_graph_model.pt")
    parser.add_argument("--run-log-path", default=None)
    parser.add_argument("--live-report-path", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--message-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if importlib.util.find_spec("torch") is None:
            raise ModuleNotFoundError(
                "PyTorch is not installed. Install with `python3 -m pip install -e '.[torch]'`."
            )
        summary = train_graph_from_splits(
            args.splits_dir,
            model_path=args.model_path,
            run_log_path=args.run_log_path,
            live_report_path=args.live_report_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            hidden_size=args.hidden_size,
            message_steps=args.message_steps,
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
