import importlib.util
import json

import pytest

from wordoku_ai.train_board import main


def test_board_tensor_from_example_marks_values_selected_cell_and_givens() -> None:
    torch = pytest.importorskip("torch")

    from wordoku_ai.train_board import BOARD_CHANNELS, board_tensor_from_example

    example = {
        "puzzle_id": "sample",
        "cell_index": 1,
        "puzzle": [0, -1, 2] + [-1] * 78,
        "givens_mask": [1, 0, 1] + [0] * 78,
        "label": 1,
    }

    tensor = board_tensor_from_example(example)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (BOARD_CHANNELS, 9, 9)
    assert tensor[1, 0, 0] == 1.0
    assert tensor[0, 0, 1] == 1.0
    assert tensor[10, 0, 1] == 1.0
    assert tensor[11, 0, 0] == 1.0


def test_board_dataset_returns_tensor_cell_label_and_mask(tmp_path) -> None:
    torch = pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_board import BOARD_CHANNELS, BoardWordokuDataset

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    dataset = BoardWordokuDataset(splits_dir / "train.jsonl")
    board, cell_index, label, candidate_mask = dataset[0]

    assert isinstance(board, torch.Tensor)
    assert board.shape == (BOARD_CHANNELS, 9, 9)
    assert cell_index.dtype == torch.long
    assert label.dtype == torch.long
    assert candidate_mask.shape == (9,)
    assert candidate_mask.sum() >= 1


def test_train_board_from_splits_writes_checkpoint_and_summary(tmp_path) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_board import train_board_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "board_model.pt"
    run_log_path = tmp_path / "runs" / "board_run.json"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    summary = train_board_from_splits(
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

    run_log = json.loads(run_log_path.read_text(encoding="utf-8"))
    assert model_path.exists()
    assert summary["model_type"] == "torch_board_cnn"
    assert summary["model_path"] == str(model_path)
    assert summary["run_log_path"] == str(run_log_path)
    assert summary["status"] == "complete"
    assert summary["completed_epochs"] == 1
    assert summary["counts"] == {"train": 90, "val": 48, "test": 42}
    assert run_log == summary


def test_board_predictor_loads_checkpoint_and_ranks_values(tmp_path) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.data import load_jsonl
    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_board import TorchBoardPredictor, train_board_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "board_model.pt"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)
    train_board_from_splits(
        splits_dir,
        model_path=model_path,
        run_log_path=tmp_path / "board_run.json",
        epochs=1,
        batch_size=16,
        hidden_size=16,
        learning_rate=0.01,
        device_name="cpu",
        seed=0,
    )
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))
    puzzle = [-1 if value is None else value for value in record["puzzle"]["cells"]]

    predictor = TorchBoardPredictor(model_path, device_name="cpu")
    ranking = predictor.rank_values(record, puzzle, 1)

    assert ranking
    assert isinstance(ranking[0][0], int)
    assert isinstance(ranking[0][1], float)


def test_main_reports_missing_torch_when_dependency_is_not_installed(tmp_path, capsys) -> None:
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is installed")

    exit_code = main([str(tmp_path), "--model-path", str(tmp_path / "model.pt")])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Install with" in captured.err


def test_main_trains_board_model_and_prints_summary(tmp_path, capsys) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "board_model.pt"
    run_log_path = tmp_path / "board_run.json"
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
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out)["model_type"] == "torch_board_cnn"
    assert run_log_path.exists()
