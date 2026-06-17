"""Small PyTorch MLP trainer for Wordoku value-prediction experiments."""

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
    FEATURE_COUNT,
    candidate_random_expected_accuracy,
    feature_vector_from_example,
    label_from_example,
    legal_candidates_from_example,
    single_candidate_rate,
)
from wordoku_ai.split import load_examples
from wordoku_ai.progress import ProgressBar, progress_enabled


CLASS_COUNT = 9


def _require_torch():
    if importlib.util.find_spec("torch") is None:
        raise ModuleNotFoundError(
            "PyTorch is not installed. Install with `python3 -m pip install -e '.[torch]'`."
        )
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    return torch, nn, DataLoader, Dataset


class TorchWordokuDataset:
    """Torch-compatible dataset backed by supervised Wordoku examples JSONL."""

    def __init__(self, path: str | Path) -> None:
        torch, _, _, Dataset = _require_torch()

        class _Dataset(Dataset):
            pass

        self._dataset_base = _Dataset
        self.torch = torch
        self.examples = load_examples(path)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        example = self.examples[index]
        features = self.torch.tensor(feature_vector_from_example(example), dtype=self.torch.float32)
        label = self.torch.tensor(label_from_example(example), dtype=self.torch.long)
        candidate_mask = self.torch.zeros(CLASS_COUNT, dtype=self.torch.bool)
        candidates = legal_candidates_from_example(example)
        if not candidates:
            candidates = set(range(CLASS_COUNT))
        for candidate in candidates:
            candidate_mask[candidate] = True
        return features, label, candidate_mask


def build_model(*, hidden_size: int = 128):
    """Create the small MLP model."""
    _, nn, _, _ = _require_torch()
    return nn.Sequential(
        nn.Linear(FEATURE_COUNT, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, CLASS_COUNT),
    )


def train_torch_from_splits(
    splits_dir: str | Path,
    *,
    model_path: str | Path,
    run_log_path: str | Path | None = None,
    live_report_path: str | Path | None = None,
    epochs: int = 10,
    batch_size: int = 256,
    hidden_size: int = 128,
    learning_rate: float = 1e-3,
    ranking_weight: float = 0.0,
    ranking_margin: float = 0.0,
    checkpoint_metric: str = "val_accuracy",
    progress: bool | None = None,
    device_name: str = "auto",
    seed: int = 0,
) -> dict[str, Any]:
    """Train a small PyTorch MLP from train/val/test split files."""
    torch, nn, DataLoader, _ = _require_torch()
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if hidden_size < 1:
        raise ValueError("hidden_size must be at least 1")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if ranking_weight < 0:
        raise ValueError("ranking_weight must be non-negative")
    if checkpoint_metric not in {"val_accuracy", "val_mrr"}:
        raise ValueError("checkpoint_metric must be val_accuracy or val_mrr")

    random.seed(seed)
    torch.manual_seed(seed)
    device = _resolve_device(torch, device_name)
    splits_dir = Path(splits_dir)
    model_path = Path(model_path)
    run_log_path = Path(run_log_path) if run_log_path is not None else _default_run_log_path(model_path)
    live_report_path = Path(live_report_path) if live_report_path is not None else None

    datasets = {
        split_name: TorchWordokuDataset(splits_dir / f"{split_name}.jsonl")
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
    progress_bar_enabled = progress_enabled(progress)

    model = build_model(hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []
    val_accuracies: list[float] = []
    epoch_history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_val_accuracy = -1.0
    best_val_mrr = -1.0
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
        progress_bar = ProgressBar(len(train_loader), f"epoch {epoch_index + 1}/{epochs}", enabled=progress_bar_enabled)
        batch_index = 0
        for features, labels, candidate_masks in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            candidate_masks = candidate_masks.to(device)

            optimizer.zero_grad()
            logits = model(features)
            masked_logits = _mask_illegal_logits(logits, candidate_masks)
            ce_loss = criterion(masked_logits, labels)
            rank_loss = _ranking_loss(logits, labels, candidate_masks, ranking_margin)
            loss = ce_loss + ranking_weight * rank_loss
            loss.backward()
            optimizer.step()

            batch_size_seen = labels.shape[0]
            total_loss += float(loss.detach().cpu()) * batch_size_seen
            total_examples += batch_size_seen
            batch_index += 1
            progress_bar.update(batch_index, postfix=f"loss={float(loss.detach().cpu()):.4f}")
        progress_bar.close()
        losses.append(total_loss / total_examples)
        val_accuracy = _accuracy(model, datasets["val"], batch_size=batch_size, device=device)
        val_metrics = _ranking_metrics(model, datasets["val"], batch_size=batch_size, device=device)
        val_accuracies.append(val_accuracy)
        train_seconds = time.perf_counter() - epoch_started_at
        epoch_history.append(
            {
                "epoch": epoch_index + 1,
                "train_loss": losses[-1],
                "val_accuracy": val_accuracy,
                "val_mrr": val_metrics["mrr"],
                "train_seconds": train_seconds,
                "examples_per_second": total_examples / train_seconds if train_seconds > 0 else 0.0,
            }
        )
        checkpoint_value = val_accuracy if checkpoint_metric == "val_accuracy" else val_metrics["mrr"]
        best_value = best_val_accuracy if checkpoint_metric == "val_accuracy" else best_val_mrr
        if checkpoint_value > best_value:
            best_epoch = epoch_index + 1
            best_val_accuracy = val_accuracy
            best_val_mrr = val_metrics["mrr"]
            best_state_dict = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        partial_summary = _run_summary(
            splits_dir=splits_dir,
            model_path=model_path,
            run_log_path=run_log_path,
            live_report_path=live_report_path,
            epochs=epochs,
            completed_epochs=epoch_index + 1,
            status="running",
            best_epoch=best_epoch,
            best_val_accuracy=best_val_accuracy,
            best_val_mrr=best_val_mrr,
            batch_size=batch_size,
            hidden_size=hidden_size,
            learning_rate=learning_rate,
            ranking_weight=ranking_weight,
            ranking_margin=ranking_margin,
            checkpoint_metric=checkpoint_metric,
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
            "model_type": "torch_mlp",
            "feature_count": FEATURE_COUNT,
            "class_count": CLASS_COUNT,
            "hidden_size": hidden_size,
            "state_dict": model.state_dict(),
        },
        model_path,
    )

    split_examples = {split_name: dataset.examples for split_name, dataset in datasets.items()}
    summary = _run_summary(
        splits_dir=splits_dir,
        model_path=model_path,
        run_log_path=run_log_path,
        live_report_path=live_report_path,
        epochs=epochs,
        completed_epochs=epochs,
        status="complete",
        best_epoch=best_epoch,
        best_val_accuracy=best_val_accuracy,
        best_val_mrr=best_val_mrr,
        batch_size=batch_size,
        hidden_size=hidden_size,
        learning_rate=learning_rate,
        ranking_weight=ranking_weight,
        ranking_margin=ranking_margin,
        checkpoint_metric=checkpoint_metric,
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
        ranking_metrics={
            split_name: _ranking_metrics(model, dataset, batch_size=batch_size, device=device)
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


def _resolve_device(torch, device_name: str):
    if device_name != "auto":
        return torch.device(device_name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _mask_illegal_logits(logits, candidate_masks):
    return logits.masked_fill(~candidate_masks, -1e9)


def _ranking_loss(logits, labels, candidate_masks, ranking_margin: float):
    torch, _, _, _ = _require_torch()
    batch_indices = torch.arange(labels.shape[0], device=logits.device)
    true_logits = logits[batch_indices, labels]
    legal_counts = candidate_masks.sum(dim=1)
    valid_examples = legal_counts > 1
    if not bool(valid_examples.any()):
        return logits.new_zeros(())
    losses = []
    for row in range(labels.shape[0]):
        if not bool(valid_examples[row]):
            continue
        negatives = candidate_masks[row].clone()
        negatives[labels[row]] = False
        negative_logits = logits[row][negatives]
        pair_losses = torch.nn.functional.softplus(ranking_margin - (true_logits[row] - negative_logits))
        losses.append(pair_losses)
    if not losses:
        return logits.new_zeros(())
    return torch.cat(losses).mean()


def _ranking_metrics(model, dataset: TorchWordokuDataset, *, batch_size: int, device) -> dict[str, Any]:
    torch, _, DataLoader, _ = _require_torch()
    if len(dataset) == 0:
        return {
            "mrr": 0.0,
            "top1": 0.0,
            "top2": 0.0,
            "top3": 0.0,
            "mean_true_rank": 0.0,
            "mean_true_probability": 0.0,
            "mean_logit_margin": 0.0,
            "by_candidate_count": {},
        }
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    mrr_sum = rank_sum = top1 = top2 = top3 = prob_sum = margin_sum = 0.0
    count = 0
    by_candidate_count: dict[str, dict[str, float]] = {}
    model.eval()
    with torch.no_grad():
        for features, labels, candidate_masks in loader:
            features = features.to(device)
            labels = labels.to(device)
            candidate_masks = candidate_masks.to(device)
            logits = model(features)
            masked_logits = _mask_illegal_logits(logits, candidate_masks)
            probs = torch.softmax(masked_logits, dim=1)
            batch_indices = torch.arange(labels.shape[0], device=logits.device)
            true_logits = logits[batch_indices, labels]
            true_probs = probs[batch_indices, labels]
            candidate_counts = candidate_masks.sum(dim=1)
            for i in range(labels.shape[0]):
                legal_indices = torch.nonzero(candidate_masks[i], as_tuple=False).flatten().tolist()
                ranked = sorted(legal_indices, key=lambda idx: (-float(logits[i, idx].item()), int(idx)))
                rank = ranked.index(int(labels[i].item())) + 1
                best_negative = max(
                    (float(logits[i, idx].item()) for idx in legal_indices if idx != int(labels[i].item())),
                    default=None,
                )
                # Single-candidate rows contribute a deterministic zero margin.
                margin = 0.0 if best_negative is None else float(true_logits[i].item() - best_negative)
                key = str(int(candidate_counts[i].item()))
                bucket = by_candidate_count.setdefault(key, {"count": 0.0, "mrr": 0.0, "top1": 0.0, "top2": 0.0, "top3": 0.0})
                bucket["count"] += 1
                bucket["mrr"] += 1.0 / rank
                bucket["top1"] += 1.0 if rank <= 1 else 0.0
                bucket["top2"] += 1.0 if rank <= 2 else 0.0
                bucket["top3"] += 1.0 if rank <= 3 else 0.0
                count += 1
                rank_sum += rank
                top1 += 1.0 if rank <= 1 else 0.0
                top2 += 1.0 if rank <= 2 else 0.0
                top3 += 1.0 if rank <= 3 else 0.0
                mrr_sum += 1.0 / rank
                prob_sum += float(true_probs[i].item())
                margin_sum += margin
    normalized_buckets = {
        key: {
            "count": int(bucket["count"]),
            "mrr": bucket["mrr"] / bucket["count"] if bucket["count"] else 0.0,
            "top1": bucket["top1"] / bucket["count"] if bucket["count"] else 0.0,
            "top2": bucket["top2"] / bucket["count"] if bucket["count"] else 0.0,
            "top3": bucket["top3"] / bucket["count"] if bucket["count"] else 0.0,
        }
        for key, bucket in by_candidate_count.items()
    }
    return {
        "mrr": mrr_sum / count if count else 0.0,
        "top1": top1 / count if count else 0.0,
        "top2": top2 / count if count else 0.0,
        "top3": top3 / count if count else 0.0,
        "mean_true_rank": rank_sum / count if count else 0.0,
        "mean_true_probability": prob_sum / count if count else 0.0,
        "mean_logit_margin": margin_sum / count if count else 0.0,
        "by_candidate_count": normalized_buckets,
    }


def _accuracy(model, dataset: TorchWordokuDataset, *, batch_size: int, device) -> float:
    torch, _, DataLoader, _ = _require_torch()
    if len(dataset) == 0:
        return 0.0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for features, labels, candidate_masks in loader:
            features = features.to(device)
            labels = labels.to(device)
            candidate_masks = candidate_masks.to(device)
            logits = _mask_illegal_logits(model(features), candidate_masks)
            predictions = logits.argmax(dim=1)
            correct += int((predictions == labels).sum().cpu())
            total += int(labels.shape[0])
    return correct / total


def _default_run_log_path(model_path: Path) -> Path:
    return Path("experiments") / "runs" / f"{model_path.stem}_run.json"


def _run_summary(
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
    best_val_mrr: float,
    batch_size: int,
    hidden_size: int,
    learning_rate: float,
    ranking_weight: float,
    ranking_margin: float,
    checkpoint_metric: str,
    seed: int,
    device,
    total_train_seconds: float,
    train_count: int,
    counts: dict[str, int],
    losses: list[float],
    val_accuracies: list[float],
    epoch_history: list[dict[str, float | int]],
    accuracy: dict[str, float] | None = None,
    ranking_metrics: dict[str, Any] | None = None,
    candidate_random_expected_accuracy: dict[str, float] | None = None,
    single_candidate_rate: dict[str, float] | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "model_type": "torch_mlp",
        "status": status,
        "completed_epochs": completed_epochs,
        "splits_dir": str(splits_dir),
        "model_path": str(model_path),
        "run_log_path": str(run_log_path),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "best_val_mrr": best_val_mrr,
        "batch_size": batch_size,
        "hidden_size": hidden_size,
        "learning_rate": learning_rate,
        "ranking_weight": ranking_weight,
        "ranking_margin": ranking_margin,
        "checkpoint_metric": checkpoint_metric,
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
    if ranking_metrics is not None:
        summary["ranking_metrics"] = ranking_metrics
    if candidate_random_expected_accuracy is not None:
        summary["candidate_random_expected_accuracy"] = candidate_random_expected_accuracy
    if single_candidate_rate is not None:
        summary["single_candidate_rate"] = single_candidate_rate
    return summary


def _write_run_log(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def _write_live_report(runs_dir: Path, live_report_path: Path | None) -> None:
    if live_report_path is None:
        return
    from wordoku_ai.report import write_html_report

    write_html_report(runs_dir, live_report_path, refresh_seconds=5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a small PyTorch MLP for Wordoku value prediction."
    )
    parser.add_argument("splits_dir", help="Directory containing train/val/test JSONL files")
    parser.add_argument(
        "--model-path",
        default="experiments/torch_mlp_model.pt",
        help="Path to write model checkpoint; default: experiments/torch_mlp_model.pt",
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
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--ranking-weight", type=float, default=0.0)
    parser.add_argument("--ranking-margin", type=float, default=0.0)
    parser.add_argument(
        "--checkpoint-metric",
        choices=("val_accuracy", "val_mrr"),
        default="val_accuracy",
    )
    parser.add_argument("--progress", dest="progress", action="store_true", help="Force progress output")
    parser.add_argument("--no-progress", dest="progress", action="store_false", help="Disable progress output")
    parser.set_defaults(progress=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        summary = train_torch_from_splits(
            args.splits_dir,
            model_path=args.model_path,
            run_log_path=args.run_log_path,
            live_report_path=args.live_report_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            hidden_size=args.hidden_size,
            learning_rate=args.learning_rate,
            ranking_weight=args.ranking_weight,
            ranking_margin=args.ranking_margin,
            checkpoint_metric=args.checkpoint_metric,
            progress=args.progress,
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
