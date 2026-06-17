import json

import pytest

from wordoku_ai.train_transformer import main


def test_peer_mask_binary_marks_unit_peers() -> None:
    torch = pytest.importorskip("torch")
    from wordoku_ai.train_transformer import peer_mask_binary

    mask = peer_mask_binary()

    assert isinstance(mask, torch.Tensor)
    assert mask.shape == (81, 81)
    assert mask[0, 1] == 1  # same row
    assert mask[0, 9] == 1  # same column
    assert mask[0, 10] == 1  # same box
    assert mask[0, 80] == 0  # unrelated cell


def test_build_transformer_model_outputs_class_logits() -> None:
    torch = pytest.importorskip("torch")
    from wordoku_ai.train_transformer import CELL_FEATURES, build_transformer_model

    model = build_transformer_model(hidden_size=16, num_layers=1, num_heads=2)
    nodes = torch.zeros((3, 81, CELL_FEATURES))
    cell_indices = torch.tensor([0, 5, 80], dtype=torch.long)
    logits = model(nodes, cell_indices)

    assert logits.shape == (3, 9)


def test_invalid_head_configuration_raises() -> None:
    pytest.importorskip("torch")
    from wordoku_ai.train_transformer import build_transformer_model

    with pytest.raises(ValueError):
        build_transformer_model(hidden_size=10, num_layers=1, num_heads=4)


def test_train_transformer_from_splits_writes_checkpoint_and_summary(tmp_path) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_transformer import train_transformer_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "tx_model.pt"
    run_log_path = tmp_path / "runs" / "tx_run.json"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    summary = train_transformer_from_splits(
        splits_dir,
        model_path=model_path,
        run_log_path=run_log_path,
        epochs=1,
        batch_size=16,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        learning_rate=0.01,
        device_name="cpu",
        seed=0,
    )

    run_log = json.loads(run_log_path.read_text(encoding="utf-8"))
    assert model_path.exists()
    assert summary["model_type"] == "torch_transformer"
    assert summary["num_layers"] == 1
    assert summary["num_heads"] == 2
    assert summary["constraint_bias"] is True
    assert summary["counts"] == {"train": 90, "val": 48, "test": 42}
    assert run_log == summary


def test_transformer_predictor_loads_checkpoint_and_ranks_values(tmp_path) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.data import load_jsonl
    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_transformer import (
        TorchTransformerPredictor,
        train_transformer_from_splits,
    )

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "tx_model.pt"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)
    train_transformer_from_splits(
        splits_dir,
        model_path=model_path,
        run_log_path=tmp_path / "tx_run.json",
        epochs=1,
        batch_size=16,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        learning_rate=0.01,
        device_name="cpu",
        seed=0,
    )
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))
    puzzle = [-1 if value is None else value for value in record["puzzle"]["cells"]]

    predictor = TorchTransformerPredictor(model_path, device_name="cpu")
    ranking = predictor.rank_values(record, puzzle, 1)

    assert ranking
    assert isinstance(ranking[0][0], int)


def test_solve_eval_dispatches_transformer_checkpoint(tmp_path) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.solve_eval import load_torch_predictor
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_transformer import (
        TorchTransformerPredictor,
        train_transformer_from_splits,
    )

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "tx_model.pt"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)
    train_transformer_from_splits(
        splits_dir,
        model_path=model_path,
        run_log_path=tmp_path / "tx_run.json",
        epochs=1,
        batch_size=16,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        learning_rate=0.01,
        device_name="cpu",
        seed=0,
    )

    predictor = load_torch_predictor(model_path, device_name="cpu")
    assert isinstance(predictor, TorchTransformerPredictor)


def test_main_trains_transformer_and_prints_summary(tmp_path, capsys) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "tx_model.pt"
    run_log_path = tmp_path / "tx_run.json"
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
            "--num-layers",
            "1",
            "--num-heads",
            "2",
            "--learning-rate",
            "0.01",
            "--device",
            "cpu",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out)["model_type"] == "torch_transformer"
