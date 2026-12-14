"""Transformer PyTorch trainer for Wordoku value prediction.

A self-attention encoder over the 81 board cells. The novel piece is
*constraint-biased attention*: the model reuses the 9x9 row/column/box peer
structure as an additive attention bias, with one learned scalar per layer
initialized to zero. The model therefore starts as a vanilla self-attention
encoder and learns how strongly to attend along the actual Wordoku constraints.
Setting ``constraint_bias=False`` recovers a plain transformer for ablation.

The cell encoding (81 cells x 11 features), dataset contract, training loop, run
logs, and predictor interface intentionally mirror ``train_graph.py`` so the
transformer is a drop-in for the existing solve / sweep / champion / figures
pipeline.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

from wordoku_ai.train import (
    legal_candidates_from_example,
)
from wordoku_ai.train_graph import GraphWordokuDataset, cell_features_from_example
from wordoku_ai.search import PEERS
from wordoku_ai.train_torch import (
    fit_supervised,
    CLASS_COUNT,
    _mask_illegal_logits,
    _require_torch,
    _resolve_device,
)

CELL_FEATURES = 11


def peer_mask_binary():
    """Return an 81x81 binary peer mask (1 where two cells share a unit)."""
    torch, _, _, _ = _require_torch()
    mask = torch.zeros((81, 81), dtype=torch.float32)
    for source, peers in enumerate(PEERS):
        for peer in peers:
            mask[source, peer] = 1.0
    return mask


def build_transformer_model(
    *,
    hidden_size: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    constraint_bias: bool = True,
):
    """Create a self-attention encoder over the 81 board cells."""
    torch, nn, _, _ = _require_torch()
    if num_layers < 1:
        raise ValueError("num_layers must be at least 1")
    if num_heads < 1 or hidden_size % num_heads != 0:
        raise ValueError("num_heads must be >= 1 and divide hidden_size")
    mask = peer_mask_binary()

    class ConstraintAttentionLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
            self.norm1 = nn.LayerNorm(hidden_size)
            self.norm2 = nn.LayerNorm(hidden_size)
            self.feed_forward = nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 2),
                nn.ReLU(),
                nn.Linear(hidden_size * 2, hidden_size),
            )
            # One learned scalar; init 0 => starts as vanilla attention.
            self.peer_weight = nn.Parameter(torch.zeros(()))

        def forward(self, x, peer_mask):
            attn_mask = peer_mask * self.peer_weight if peer_mask is not None else None
            attended, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
            x = self.norm1(x + attended)
            x = self.norm2(x + self.feed_forward(x))
            return x

    class TransformerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.constraint_bias = constraint_bias
            self.register_buffer("peer_mask", mask)
            self.input_proj = nn.Linear(CELL_FEATURES, hidden_size)
            self.position = nn.Parameter(torch.zeros(81, hidden_size))
            nn.init.normal_(self.position, std=0.02)
            self.layers = nn.ModuleList(ConstraintAttentionLayer() for _ in range(num_layers))
            self.head = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, CLASS_COUNT),
            )

        def forward(self, nodes, cell_indices):
            hidden = self.input_proj(nodes) + self.position
            peer_mask = self.peer_mask if self.constraint_bias else None
            for layer in self.layers:
                hidden = layer(hidden, peer_mask)
            batch_size = hidden.shape[0]
            selected = hidden[torch.arange(batch_size, device=nodes.device), cell_indices]
            pooled = hidden.mean(dim=1)
            return self.head(torch.cat([selected, pooled], dim=1))

    return TransformerModel()


class TorchTransformerPredictor:
    """Value predictor backed by a trained transformer checkpoint."""

    def __init__(self, model_path: str | Path, *, device_name: str = "auto") -> None:
        torch, _, _, _ = _require_torch()
        self.torch = torch
        self.device = _resolve_device(torch, device_name)
        checkpoint = torch.load(model_path, map_location=self.device)
        if checkpoint.get("model_type") != "torch_transformer":
            raise ValueError("checkpoint model_type must be torch_transformer")
        self.model = build_transformer_model(
            hidden_size=checkpoint["hidden_size"],
            num_layers=checkpoint["num_layers"],
            num_heads=checkpoint["num_heads"],
            constraint_bias=checkpoint.get("constraint_bias", True),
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


def train_transformer_from_splits(
    splits_dir: str | Path,
    *,
    model_path: str | Path,
    run_log_path: str | Path | None = None,
    live_report_path: str | Path | None = None,
    epochs: int = 10,
    batch_size: int = 256,
    hidden_size: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    constraint_bias: bool = True,
    learning_rate: float = 1e-3,
    device_name: str = "auto",
    seed: int = 0,
) -> dict[str, Any]:
    """Train a transformer model from train/val split files."""
    torch, nn, DataLoader, _ = _require_torch()
    if epochs < 1 or batch_size < 1 or hidden_size < 1 or num_layers < 1:
        raise ValueError("epochs, batch_size, hidden_size, and num_layers must be positive")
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
        build=build_transformer_model,
        num_layers=num_layers,
        num_heads=num_heads,
        constraint_bias=constraint_bias,
        metadata=dict(model_type="torch_transformer", cell_features=CELL_FEATURES),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a transformer Wordoku model.")
    parser.add_argument("splits_dir")
    parser.add_argument("--model-path", default="experiments/torch_transformer_model.pt")
    parser.add_argument("--run-log-path", default=None)
    parser.add_argument("--live-report-path", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument(
        "--no-constraint-bias",
        action="store_true",
        help="Disable constraint-biased attention (vanilla transformer ablation).",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if importlib.util.find_spec("torch") is None:
            raise ModuleNotFoundError(
                "PyTorch is not installed. Install with `python3 -m pip install -e '.[torch]'`."
            )
        summary = train_transformer_from_splits(
            args.splits_dir,
            model_path=args.model_path,
            run_log_path=args.run_log_path,
            live_report_path=args.live_report_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            constraint_bias=not args.no_constraint_bias,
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
