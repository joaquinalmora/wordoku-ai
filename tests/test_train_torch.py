import importlib.util
import json

import pytest

from wordoku_ai.train_torch import main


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
    assert summary["total_train_seconds"] >= 0
    assert summary["examples_per_second"] > 0
    assert summary["counts"] == {"train": 90, "val": 48, "test": 42}
    assert len(summary["epoch_history"]) == 1
    assert summary["epoch_history"][0]["epoch"] == 1
    assert summary["epoch_history"][0]["train_seconds"] >= 0
    assert summary["epoch_history"][0]["examples_per_second"] > 0
    assert len(summary["accuracy_by_epoch"]["val"]) == 1
    assert set(summary["accuracy"]) == {"train", "val", "test"}
    assert set(summary["candidate_random_expected_accuracy"]) == {"train", "val", "test"}
    assert run_log == summary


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
