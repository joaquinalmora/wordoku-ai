import json

import pytest


def test_select_mrv_cell_prefers_most_constrained() -> None:
    pytest.importorskip("torch")
    from wordoku_ai.train_rl import _select_mrv_cell

    board = [-1] * 81
    givens = [0] * 81
    # Fill row 0 (cols 1-8) so cell 0 has a single legal candidate.
    for col in range(1, 9):
        board[col] = col - 1  # values 0..7 in cols 1..8
    selection = _select_mrv_cell("p", board, givens)
    assert selection is not None
    cell, candidates = selection
    assert cell == 0
    assert candidates == {8}


def test_full_board_returns_none() -> None:
    pytest.importorskip("torch")
    from wordoku_ai.train_rl import _select_mrv_cell

    board = [i % 9 for i in range(81)]
    assert _select_mrv_cell("p", board, [0] * 81) is None


def _train_base_mlp(tmp_path):
    from wordoku_ai.preprocess import preprocess_jsonl
    from wordoku_ai.split import write_splits
    from wordoku_ai.train_torch import train_torch_from_splits

    examples_path = tmp_path / "examples.jsonl"
    splits_dir = tmp_path / "splits"
    base_path = tmp_path / "base_mlp.pt"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples_path)
    write_splits(examples_path, splits_dir, seed=7)
    train_torch_from_splits(
        splits_dir,
        model_path=base_path,
        run_log_path=tmp_path / "base_run.json",
        epochs=1,
        batch_size=16,
        hidden_size=16,
        learning_rate=0.01,
        device_name="cpu",
        seed=0,
    )
    return splits_dir, base_path


def test_train_rl_finetunes_and_writes_checkpoint(tmp_path) -> None:
    pytest.importorskip("torch")
    import torch

    from wordoku_ai.train_rl import train_rl_from_records

    splits_dir, base_path = _train_base_mlp(tmp_path)
    model_path = tmp_path / "rl_model.pt"
    run_log_path = tmp_path / "runs" / "rl_run.json"

    summary = train_rl_from_records(
        "data/raw/sample_levels.jsonl",
        base_checkpoint=base_path,
        splits_dir=splits_dir,
        model_path=model_path,
        run_log_path=run_log_path,
        updates=2,
        batch_puzzles=2,
        learning_rate=1e-4,
        eval_every=0,
        eval_puzzles=4,
        device_name="cpu",
        seed=0,
    )

    run_log = json.loads(run_log_path.read_text(encoding="utf-8"))
    assert model_path.exists()
    assert summary["status"] == "complete"
    assert summary["completed_updates"] == 2
    assert "val_greedy_solve_before" in summary
    assert "val_greedy_solve_after" in summary
    assert len(summary["reward_by_update"]) == 2
    assert run_log == summary

    # The fine-tuned checkpoint must still load as a torch_mlp predictor.
    checkpoint = torch.load(model_path, map_location="cpu")
    assert checkpoint["model_type"] == "torch_mlp"


def test_rl_checkpoint_dispatches_through_solve_eval(tmp_path) -> None:
    pytest.importorskip("torch")
    from wordoku_ai.solve_eval import load_torch_predictor
    from wordoku_ai.train_rl import train_rl_from_records

    splits_dir, base_path = _train_base_mlp(tmp_path)
    model_path = tmp_path / "rl_model.pt"
    train_rl_from_records(
        "data/raw/sample_levels.jsonl",
        base_checkpoint=base_path,
        splits_dir=splits_dir,
        model_path=model_path,
        run_log_path=tmp_path / "rl_run.json",
        updates=1,
        batch_puzzles=2,
        eval_every=0,
        eval_puzzles=4,
        device_name="cpu",
        seed=0,
    )
    predictor = load_torch_predictor(model_path, device_name="cpu")
    assert predictor is not None
