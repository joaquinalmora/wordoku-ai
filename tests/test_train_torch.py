import importlib.util
import json

import pytest

from wordoku_ai.train_torch import _ranking_loss, _ranking_metrics, main


def test_main_reports_missing_torch_when_dependency_is_not_installed(tmp_path, capsys) -> None:
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is installed")

    exit_code = main([str(tmp_path), "--model-path", str(tmp_path / "model.pt")])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Install with" in captured.err


def test_torch_dataset_returns_feature_label_and_candidate_mask(tmp_path) -> None:
    torch = pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train import FEATURE_COUNT
    from wordoku_ai.train_torch import TorchWordokuDataset

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    dataset = TorchWordokuDataset(splits_dir / "train.jsonl")
    features, label, candidate_mask = dataset[0]

    assert isinstance(features, torch.Tensor)
    assert features.shape == (FEATURE_COUNT,)
    assert label.dtype == torch.long
    assert candidate_mask.shape == (9,)
    assert candidate_mask.sum() >= 1


def test_ranking_loss_ignores_single_candidate_examples() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[2.0, 1.0, 0.5], [0.2, 0.1, -0.3]])
    labels = torch.tensor([0, 1])
    candidate_masks = torch.tensor([[True, True, False], [False, True, False]])

    loss = _ranking_loss(logits, labels, candidate_masks, ranking_margin=0.0)

    expected = torch.nn.functional.softplus(torch.tensor(-1.0)).mean()
    assert torch.isclose(loss, expected)


def test_ranking_loss_returns_zero_for_no_valid_pairs() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[2.0, 1.0, 0.5]])
    labels = torch.tensor([0])
    candidate_masks = torch.tensor([[True, False, False]])

    loss = _ranking_loss(logits, labels, candidate_masks, ranking_margin=0.0)

    assert loss.shape == ()
    assert loss.item() == 0.0


def test_ranking_metrics_reports_mrr_and_candidate_buckets(tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")

    class DummyModel(torch.nn.Module):
        def forward(self, features):
            return torch.tensor([
                [3.0, 1.0, 2.0],
                [0.0, 2.0, 1.0],
            ], dtype=torch.float32)

    class DummyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return (
                torch.zeros(1, dtype=torch.float32),
                torch.tensor([0, 1][index], dtype=torch.long),
                torch.tensor([[True, True, True], [True, True, False]][index], dtype=torch.bool),
            )

    metrics = _ranking_metrics(DummyModel(), DummyDataset(), batch_size=2, device=torch.device("cpu"))

    assert metrics["mrr"] == pytest.approx((1.0 + 1.0) / 2)
    assert metrics["top1"] == pytest.approx(1.0)
    assert metrics["top2"] == pytest.approx(1.0)
    assert metrics["top3"] == pytest.approx(1.0)
    assert metrics["by_candidate_count"]["2"]["count"] == 1
    assert metrics["by_candidate_count"]["3"]["count"] == 1
    assert metrics["by_candidate_count"]["2"]["mrr"] == pytest.approx(1.0)
    assert metrics["by_candidate_count"]["3"]["mrr"] == pytest.approx(1.0)


def test_ranking_metrics_uses_tie_break_by_candidate_index() -> None:
    torch = pytest.importorskip("torch")

    class DummyModel(torch.nn.Module):
        def forward(self, features):
            return torch.tensor([[2.0, 2.0, 1.0]], dtype=torch.float32)

    class DummyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return (
                torch.zeros(1, dtype=torch.float32),
                torch.tensor(1, dtype=torch.long),
                torch.tensor([True, True, True], dtype=torch.bool),
            )

    metrics = _ranking_metrics(DummyModel(), DummyDataset(), batch_size=1, device=torch.device("cpu"))

    assert metrics["mean_true_rank"] == pytest.approx(2.0)
    assert metrics["mrr"] == pytest.approx(0.5)


def test_ranking_metrics_margin_is_against_best_negative() -> None:
    torch = pytest.importorskip("torch")

    class DummyModel(torch.nn.Module):
        def forward(self, features):
            return torch.tensor([[4.0, 1.0, 3.5]], dtype=torch.float32)

    class DummyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return (
                torch.zeros(1, dtype=torch.float32),
                torch.tensor(0, dtype=torch.long),
                torch.tensor([True, True, True], dtype=torch.bool),
            )

    metrics = _ranking_metrics(DummyModel(), DummyDataset(), batch_size=1, device=torch.device("cpu"))

    assert metrics["mean_logit_margin"] == pytest.approx(0.5)


def test_train_torch_from_splits_writes_checkpoint_and_summary(tmp_path) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_torch import train_torch_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "torch_model.pt"
    run_log_path = tmp_path / "runs" / "torch_run.json"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    summary = train_torch_from_splits(
        splits_dir,
        model_path=model_path,
        run_log_path=run_log_path,
        epochs=1,
        batch_size=16,
        hidden_size=16,
        learning_rate=0.01,
        device_name="cpu",
        seed=0,
    )

    assert model_path.exists()
    assert run_log_path.exists()
    run_log = json.loads(run_log_path.read_text(encoding="utf-8"))
    assert summary["model_type"] == "torch_mlp"
    assert summary["model_path"] == str(model_path)
    assert summary["run_log_path"] == str(run_log_path)
    assert summary["epochs"] == 1
    assert summary["best_epoch"] == 1
    assert summary["best_val_accuracy"] == summary["accuracy"]["val"]
    assert summary["checkpoint_metric"] == "val_accuracy"
    assert summary["ranking_weight"] == 0.0
    assert summary["ranking_margin"] == 0.0
    assert "ranking_metrics" in summary
    assert "val" in summary["ranking_metrics"]
    assert summary["total_train_seconds"] >= 0
    assert summary["examples_per_second"] > 0
    assert summary["counts"] == {"train": 90, "val": 48}
    assert len(summary["epoch_history"]) == 1
    assert summary["epoch_history"][0]["epoch"] == 1
    assert summary["epoch_history"][0]["train_seconds"] >= 0
    assert summary["epoch_history"][0]["examples_per_second"] > 0
    assert len(summary["accuracy_by_epoch"]["val"]) == 1
    assert set(summary["accuracy"]) == {"train", "val"}
    assert set(summary["candidate_random_expected_accuracy"]) == {"train", "val"}
    assert run_log == summary


def test_train_torch_uses_ranking_metric_for_checkpoint_selection(monkeypatch, tmp_path) -> None:
    pytest.importorskip("torch")

    import wordoku_ai.train_torch as train_torch

    calls = {"accuracy": 0, "ranking": 0}

    def fake_ranking_metrics(model, dataset, *, batch_size, device):
        calls["ranking"] += 1
        return {
            "mrr": 0.2 if calls["ranking"] == 1 else 0.95,
            "top1": 0.9 if calls["ranking"] == 1 else 0.1,
            "top2": 0.0,
            "top3": 0.0,
            "mean_true_rank": 1.0,
            "mean_true_probability": 0.5,
            "mean_logit_margin": 0.0,
            "by_candidate_count": {},
        }

    monkeypatch.setattr(train_torch, "_ranking_metrics", fake_ranking_metrics)

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "torch_model.pt"
    run_log_path = tmp_path / "runs" / "torch_run.json"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    summary = train_torch.train_torch_from_splits(
        splits_dir,
        model_path=model_path,
        run_log_path=run_log_path,
        epochs=2,
        batch_size=16,
        hidden_size=16,
        learning_rate=0.01,
        ranking_weight=0.0,
        ranking_margin=0.0,
        checkpoint_metric="val_mrr",
        device_name="cpu",
        seed=0,
    )

    assert summary["checkpoint_metric"] == "val_mrr"
    assert summary["best_val_mrr"] == 0.95
    assert summary["best_epoch"] == 2
    assert summary["accuracy_by_epoch"]["val"][0] > summary["accuracy_by_epoch"]["val"][1]


def test_main_accepts_ranking_cli_args(monkeypatch) -> None:
    captured = {}

    def fake_train(*args, **kwargs):
        captured.update(kwargs)
        return {"model_path": "x"}

    import wordoku_ai.train_torch as train_torch

    monkeypatch.setattr(train_torch, "train_torch_from_splits", fake_train)

    assert main(["splits", "--ranking-weight", "0.2", "--ranking-margin", "0.1", "--checkpoint-metric", "val_mrr"]) == 0
    assert captured["ranking_weight"] == 0.2
    assert captured["ranking_margin"] == 0.1
    assert captured["checkpoint_metric"] == "val_mrr"


def test_main_progress_defaults_off_when_not_tty(monkeypatch) -> None:
    captured = {}

    def fake_train(*args, **kwargs):
        captured.update(kwargs)
        return {"model_path": "x"}

    import wordoku_ai.train_torch as train_torch

    monkeypatch.setattr(train_torch, "train_torch_from_splits", fake_train)
    monkeypatch.setattr(train_torch.sys.stderr, "isatty", lambda: False)

    assert main(["splits"]) == 0
    assert captured["progress"] is None


def test_train_torch_from_splits_writes_live_report(tmp_path) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_torch import train_torch_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "torch_model.pt"
    run_log_path = tmp_path / "runs" / "torch_run.json"
    live_report_path = tmp_path / "reports" / "index.html"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    summary = train_torch_from_splits(
        splits_dir,
        model_path=model_path,
        run_log_path=run_log_path,
        live_report_path=live_report_path,
        epochs=1,
        batch_size=16,
        hidden_size=16,
        learning_rate=0.01,
        device_name="cpu",
        seed=0,
    )

    run_log = json.loads(run_log_path.read_text(encoding="utf-8"))
    html = live_report_path.read_text(encoding="utf-8")
    assert summary["status"] == "complete"
    assert run_log["status"] == "complete"
    assert run_log["completed_epochs"] == 1
    assert "Training Progress" in html
    assert "torch_model.pt" in html


def test_main_trains_torch_model_and_prints_summary(tmp_path, capsys) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "torch_model.pt"
    run_log_path = tmp_path / "torch_run.json"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    exit_code = main(
        [
            str(splits_dir),
            "--model-path",
            str(model_path),
            "--run-log-path",
            str(run_log_path),
            "--epochs",
            "1",
            "--batch-size",
            "16",
            "--hidden-size",
            "16",
            "--learning-rate",
            "0.01",
            "--device",
            "cpu",
            "--live-report-path",
            str(tmp_path / "report.html"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out)["model_path"] == str(model_path)
    assert run_log_path.exists()


def test_compact_batches_match_feature_contract(tmp_path):
    pytest.importorskip("torch")
    from wordoku_ai.train_torch import TorchWordokuDataset
    from wordoku_ai.train import feature_vector_from_example
    from wordoku_ai.preprocess import preprocess_jsonl
    path = tmp_path / "x.jsonl"
    preprocess_jsonl("data/raw/sample_levels.jsonl", path)
    ds = TorchWordokuDataset(path)
    features, labels, masks = next(ds.batches(8))
    for i, line in enumerate(path.read_text().splitlines()[:8]):
        row = json.loads(line)
        assert features[i].tolist() == feature_vector_from_example(row)
        assert labels[i].item() == row["label"]
        assert masks[i].tolist() == features[i,-9:].bool().tolist()


def test_ranking_no_float64_conversion_on_float32_backend():
    torch = pytest.importorskip("torch")
    from torch.utils._python_dispatch import TorchDispatchMode

    class Float32Only(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            assert kwargs.get("dtype") != torch.float64, "float64 is unavailable on MPS"
            return func(*args, **kwargs)

    data = torch.utils.data.TensorDataset(
        torch.tensor([[3., 2., 1.], [3., 2., 1.]]), torch.tensor([2, 1]),
        torch.ones((2,3),dtype=torch.bool))
    with Float32Only():
        result = _ranking_metrics(torch.nn.Identity(),data,batch_size=2,device=torch.device("cpu"))
    assert result["mrr"] == pytest.approx((1/3 + 1/2) / 2)
