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
    active_feature_indices_from_example,
    label_from_example,
)
from wordoku_ai.split import split_ids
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
    """Cache binary features as bytes, expanding only the current mini-batch."""

    def __init__(self, path):
        torch, _, _, _ = _require_torch()
        import numpy as np

        with Path(path).open() as rows:
            size = sum(bool(row.strip()) for row in rows)
        x = np.zeros((size, FEATURE_COUNT), dtype=np.uint8)
        y = np.empty(size, dtype=np.int64)
        with Path(path).open() as rows:
            for i, row in enumerate(line for line in rows if line.strip()):
                example = json.loads(row)
                x[i, active_feature_indices_from_example(example)] = 1
                y[i] = label_from_example(example)
                if not x[i, FEATURE_COUNT - CLASS_COUNT + y[i]]:
                    raise ValueError("label must be a legal candidate")
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
        self.torch = torch

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        x = self.x[index].float()
        return x, self.y[index], x[..., -CLASS_COUNT:].bool()

    def batches(self, batch_size, generator=None):
        order = (
            self.torch.randperm(len(self), generator=generator)
            if generator is not None
            else self.torch.arange(len(self))
        )
        for indices in order.split(batch_size):
            if len(indices):
                yield self[indices]


def _batches(dataset, batch_size, generator=None):
    if isinstance(dataset, TorchWordokuDataset):
        return dataset.batches(batch_size, generator)
    _, _, DataLoader, _ = _require_torch()
    return DataLoader(dataset, batch_size=batch_size, shuffle=generator is not None, generator=generator)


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
    training_inputs_sha256: str | None = None,
) -> dict[str, Any]:
    """Train a small PyTorch MLP from train/val split files."""
    metadata = dict(model_type="torch_mlp", feature_count=FEATURE_COUNT)
    if training_inputs_sha256 is not None:
        metadata["training_inputs_sha256"] = training_inputs_sha256
    return fit_supervised(
        splits_dir,
        model_path=model_path,
        run_log_path=run_log_path,
        live_report_path=live_report_path,
        epochs=epochs,
        batch_size=batch_size,
        hidden_size=hidden_size,
        learning_rate=learning_rate,
        ranking_weight=ranking_weight,
        ranking_margin=ranking_margin,
        checkpoint_metric=checkpoint_metric,
        progress=progress,
        device_name=device_name,
        seed=seed,
        dataset_type=TorchWordokuDataset,
        build=build_model,
        metadata=metadata,
    )


def fit_supervised(
    splits_dir,
    *,
    model_path,
    run_log_path,
    live_report_path,
    epochs,
    batch_size,
    hidden_size,
    learning_rate,
    device_name,
    seed,
    dataset_type,
    build,
    metadata,
    ranking_weight=0.0,
    ranking_margin=0.0,
    checkpoint_metric="val_accuracy",
    progress=None,
    **architecture,
):
    """All policies share minibatching, validation, selection and checkpointing."""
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
    split_ids(splits_dir)
    model_path = Path(model_path)
    run_log_path = Path(run_log_path) if run_log_path is not None else _default_run_log_path(model_path)
    live_report_path = Path(live_report_path) if live_report_path is not None else None

    datasets = {
        split_name: dataset_type(splits_dir / f"{split_name}.jsonl") for split_name in ("train", "val")
    }
    if len(datasets["train"]) == 0:
        raise ValueError("training examples must not be empty")

    generator = torch.Generator()
    generator.manual_seed(seed)
    progress_bar_enabled = progress_enabled(progress)

    model = build(hidden_size=hidden_size, **architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []
    val_accuracies: list[float] = []
    epoch_history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_val_accuracy = -1.0
    best_val_mrr = -1.0
    best_state_dict = {
        name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
    }

    training_started_at = time.perf_counter()
    for epoch_index in range(epochs):
        epoch_started_at = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_examples = 0
        progress_bar = ProgressBar(
            (len(datasets["train"]) + batch_size - 1) // batch_size,
            f"epoch {epoch_index + 1}/{epochs}",
            enabled=progress_bar_enabled,
        )
        batch_index = 0
        for *inputs, labels, candidate_masks in _batches(datasets["train"], batch_size, generator):
            inputs = [x.to(device) for x in inputs]
            labels = labels.to(device)
            candidate_masks = candidate_masks.to(device)

            optimizer.zero_grad()
            logits = model(*inputs)
            masked_logits = _mask_illegal_logits(logits, candidate_masks)
            loss = criterion(masked_logits, labels)
            if ranking_weight:
                loss = loss + ranking_weight * _ranking_loss(
                    logits, labels, candidate_masks, ranking_margin
                )
            loss.backward()
            optimizer.step()

            batch_size_seen = labels.shape[0]
            total_loss += float(loss.detach().cpu()) * batch_size_seen
            total_examples += batch_size_seen
            batch_index += 1
            progress_bar.update(batch_index, postfix=f"loss={float(loss.detach().cpu()):.4f}")
        progress_bar.close()
        losses.append(total_loss / total_examples)
        val_metrics = _ranking_metrics(model, datasets["val"], batch_size=batch_size, device=device)
        val_accuracy = val_metrics["top1"]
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
                name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
            }
        elapsed = time.perf_counter() - training_started_at
        summary = dict(
            metadata,
            **architecture,
            status="running",
            completed_epochs=epoch_index + 1,
            splits_dir=str(splits_dir),
            model_path=str(model_path),
            run_log_path=str(run_log_path),
            epochs=epochs,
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
            device=str(device),
            total_train_seconds=elapsed,
            examples_per_second=total_examples * (epoch_index + 1) / elapsed,
            counts={k: len(ds) for k, ds in datasets.items()},
            loss=dict(train=losses[-1], train_by_epoch=losses),
            accuracy_by_epoch=dict(val=val_accuracies),
            epoch_history=epoch_history,
        )
        if live_report_path is not None:
            summary["live_report_path"] = str(live_report_path)
        _write_run_log(run_log_path, summary)
        _write_live_report(run_log_path.parent, live_report_path)

    model.load_state_dict(best_state_dict)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            metadata,
            **architecture,
            class_count=CLASS_COUNT,
            hidden_size=hidden_size,
            state_dict=best_state_dict,
        ),
        model_path,
    )
    summary["status"] = "complete"
    summary["ranking_metrics"] = {
        k: _ranking_metrics(model, ds, batch_size=batch_size, device=device)
        for k, ds in datasets.items()
    }
    summary["accuracy"] = {k: m["top1"] for k, m in summary["ranking_metrics"].items()}
    summary["candidate_random_expected_accuracy"] = {}
    summary["single_candidate_rate"] = {}
    for k, metrics in summary["ranking_metrics"].items():
        buckets = metrics["by_candidate_count"]
        size = len(datasets[k])
        uniform = sum(b["count"] / int(n) for n, b in buckets.items())
        summary["candidate_random_expected_accuracy"][k] = uniform / size if size else 0.0
        singles = buckets.get("1", {}).get("count", 0)
        summary["single_candidate_rate"][k] = singles / size if size else 0.0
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
    negatives = candidate_masks.clone()
    negatives[batch_indices, labels] = False
    if not bool(valid_examples.any()):
        return logits.new_zeros(())
    return torch.nn.functional.softplus(
        (ranking_margin + logits - true_logits[:, None])[negatives]
    ).mean()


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
    loader = _batches(dataset, batch_size)
    mrr_sum = rank_sum = top1 = top2 = top3 = prob_sum = margin_sum = 0.0
    count = 0
    by_candidate_count: dict[str, dict[str, float]] = {}
    model.eval()
    with torch.no_grad():
        for *inputs, labels, candidate_masks in loader:
            inputs = [x.to(device) for x in inputs]
            labels = labels.to(device)
            candidate_masks = candidate_masks.to(device)
            logits = model(*inputs)
            masked_logits = _mask_illegal_logits(logits, candidate_masks)
            probs = torch.softmax(masked_logits, dim=1)
            batch_indices = torch.arange(labels.shape[0], device=logits.device)
            true_logits = logits[batch_indices, labels]
            true_probs = probs[batch_indices, labels]
            candidate_counts = candidate_masks.sum(dim=1)
            classes = torch.arange(logits.shape[1], device=device)
            ahead = (logits > true_logits[:, None]) | (
                (logits == true_logits[:, None]) & (classes < labels[:, None])
            )
            ranks = (ahead & candidate_masks).sum(1) + 1
            negative = masked_logits.masked_fill(classes == labels[:, None], -torch.inf).max(1).values
            margins = torch.where(candidate_counts > 1, true_logits - negative, 0)
            rank_sum += ranks.sum().item()
            prob_sum += true_probs.sum().item()
            margin_sum += margins.sum().item()
            count += len(labels)
            for size in candidate_counts.unique().tolist():
                subset = ranks[candidate_counts == size]
                bucket = by_candidate_count.setdefault(
                    str(size), dict(count=0, mrr=0.0, top1=0, top2=0, top3=0)
                )
                bucket["count"] += len(subset)
                # Accumulate in Python double precision without creating float64 tensors on MPS.
                bucket["mrr"] += sum(1.0 / rank for rank in subset.tolist())
                for k in (1, 2, 3):
                    bucket[f"top{k}"] += (subset <= k).sum().item()
    mrr_sum, top1, top2, top3 = (
        sum(bucket[k] for bucket in by_candidate_count.values()) for k in ("mrr", "top1", "top2", "top3")
    )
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


def _default_run_log_path(model_path: Path) -> Path:
    return Path("experiments") / "runs" / f"{model_path.stem}_run.json"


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
    parser.add_argument("splits_dir", help="Directory containing train/val JSONL files")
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
    parser.add_argument(
        "--no-progress", dest="progress", action="store_false", help="Disable progress output"
    )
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
