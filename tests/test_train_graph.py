import json

import pytest

from wordoku_ai.train_graph import main


def test_peer_adjacency_connects_row_column_and_box_peers() -> None:
    adjacency = pytest.importorskip("torch")
    from wordoku_ai.train_graph import peer_adjacency

    matrix = peer_adjacency()

    assert isinstance(matrix, adjacency.Tensor)
    assert matrix.shape == (81, 81)
    assert matrix[0, 1] > 0
    assert matrix[0, 9] > 0
    assert matrix[0, 10] > 0
    assert matrix[0, 80] == 0


def test_graph_dataset_returns_nodes_cell_label_and_mask(tmp_path) -> None:
    torch = pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_graph import CELL_FEATURES, GraphWordokuDataset

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    dataset = GraphWordokuDataset(splits_dir / "train.jsonl")
    nodes, cell_index, label, candidate_mask = dataset[0]

    assert isinstance(nodes, torch.Tensor)
    assert nodes.shape == (81, CELL_FEATURES)
    assert cell_index.dtype == torch.long
    assert label.dtype == torch.long
    assert candidate_mask.shape == (9,)


def test_train_graph_from_splits_writes_checkpoint_and_summary(tmp_path) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_graph import train_graph_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "graph_model.pt"
    run_log_path = tmp_path / "runs" / "graph_run.json"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)

    summary = train_graph_from_splits(
        splits_dir,
        model_path=model_path,
        run_log_path=run_log_path,
        epochs=1,
        batch_size=16,
        hidden_size=16,
        message_steps=1,
        learning_rate=0.01,
        device_name="cpu",
        seed=0,
    )

    run_log = json.loads(run_log_path.read_text(encoding="utf-8"))
    assert model_path.exists()
    assert summary["model_type"] == "torch_constraint_graph"
    assert summary["message_steps"] == 1
    assert summary["counts"] == {"train": 90, "val": 48, "test": 42}
    assert run_log == summary


def test_graph_predictor_loads_checkpoint_and_ranks_values(tmp_path) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.data import load_jsonl
    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_graph import TorchGraphPredictor, train_graph_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "graph_model.pt"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)
    train_graph_from_splits(
        splits_dir,
        model_path=model_path,
        run_log_path=tmp_path / "graph_run.json",
        epochs=1,
        batch_size=16,
        hidden_size=16,
        message_steps=1,
        learning_rate=0.01,
        device_name="cpu",
        seed=0,
    )
    record = next(load_jsonl("data/raw/sample_levels.jsonl"))
    puzzle = [-1 if value is None else value for value in record["puzzle"]["cells"]]

    predictor = TorchGraphPredictor(model_path, device_name="cpu")
    ranking = predictor.rank_values(record, puzzle, 1)

    assert ranking
    assert isinstance(ranking[0][0], int)


def test_main_trains_graph_model_and_prints_summary(tmp_path, capsys) -> None:
    pytest.importorskip("torch")

    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "graph_model.pt"
    run_log_path = tmp_path / "graph_run.json"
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
            "--message-steps",
            "1",
            "--learning-rate",
            "0.01",
            "--device",
            "cpu",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out)["model_type"] == "torch_constraint_graph"
