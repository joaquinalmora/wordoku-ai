import json

import pytest

pytest.importorskip("matplotlib")

from wordoku_ai.figures import generate_figures, _beam_x  # noqa: E402


def test_beam_x_parses_strategy_names() -> None:
    assert _beam_x("greedy") == 1.0
    assert _beam_x("beam32") == 32.0
    assert _beam_x("beam128") == 128.0


def _write_min_workspace(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    (runs_dir / "torch_mlp_h256_e20_failure_augmented_production_20260614.json").write_text(
        json.dumps(
            {
                "model_type": "torch_mlp",
                "model_path": "m.pt",
                "best_epoch": 2,
                "loss": {"train_by_epoch": [0.9, 0.8, 0.7]},
                "accuracy_by_epoch": {"val": [0.5, 0.58, 0.6]},
                "accuracy": {"test": 0.602},
                "candidate_random_expected_accuracy": {"val": 0.404, "test": 0.404},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "champion_20260616.json").write_text(
        json.dumps(
            {
                "champion_type": "wordoku_solver_champion",
                "result": {
                    "solve_rate": 0.9953,
                    "easy_solve_rate": 1.0,
                    "medium_solve_rate": 1.0,
                    "hard_solve_rate": 0.9859,
                },
            }
        ),
        encoding="utf-8",
    )
    return runs_dir


def test_generate_figures_writes_pngs_and_manifest(tmp_path) -> None:
    runs_dir = _write_min_workspace(tmp_path)
    out_dir = tmp_path / "figures"
    manifest = generate_figures(runs_dir, tmp_path, out_dir)

    names = {fig["name"] for fig in manifest["written"]}
    assert "accuracy_vs_solve" in names
    assert "training_curve" in names
    assert "difficulty" in names
    for fig in manifest["written"]:
        assert (out_dir / f"{fig['name']}.png").exists()
    assert (out_dir / "figures_manifest.json").exists()


def test_generate_figures_skips_missing_sources(tmp_path) -> None:
    out_dir = tmp_path / "figures"
    manifest = generate_figures(tmp_path / "empty_runs", tmp_path, out_dir)

    assert manifest["written"] == []
    skipped = {fig["name"] for fig in manifest["skipped"]}
    assert "accuracy_vs_solve" in skipped
    assert "cell_selector_ablation" in skipped
