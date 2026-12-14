import pytest
from wordoku_ai.champion import main
from wordoku_ai.benchmark import MANIFEST, read


def test_demo_uses_pinned_model_and_known_records(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "demo.json"
    assert main(["--manifest", str(MANIFEST), "--output-path", str(path)]) == 0
    saved = read(path)
    manifest = read(MANIFEST)
    assert saved["checkpoint"] == manifest["checkpoint"]
    assert saved["result"]["record_count"] == 8
    assert saved["result"]["total_model_calls"] < saved["result"]["total_nodes_expanded"]
    assert saved["result"]["adaptive_attempts"] == next(
        c["settings"]["adaptive_attempts"]
        for c in manifest["configs"]
        if c["name"] == "mlp-adaptive"
    )


def test_missing_manifest_fails(tmp_path):
    assert main(["--manifest", str(tmp_path / "missing.json")]) == 1


@pytest.mark.parametrize("module", ["champion", "simulator"])
def test_historical_search_refused_before_replay(module, tmp_path, capsys):
    from wordoku_ai import champion, simulator

    runner = champion.main if module == "champion" else simulator.main
    out = "--output-path" if module == "champion" else "--output-dir"
    path = tmp_path / "replay"
    assert runner(["--manifest", "experiments/clean/manifest.json", out, str(path)]) == 1
    assert "search" in capsys.readouterr().err.lower()
    assert not path.exists()


def test_changed_training_sources_are_disclosed_during_demo(capsys, monkeypatch):
    pytest.importorskip("torch")
    from wordoku_ai import benchmark

    actual = benchmark.sources()
    monkeypatch.setattr(benchmark, "sources", lambda: dict(actual, train_torch="changed"))
    assert main(["--manifest", str(MANIFEST)]) == 0
    warning = capsys.readouterr().err
    assert "train_torch" in warning and "source" in warning.lower()


def test_demo_discloses_legacy_training_inputs(tmp_path, capsys):
    pytest.importorskip("torch")
    path = tmp_path / "demo.json"
    assert main(["--output-path", str(path)]) == 0
    assert read(path)["checkpoint_provenance"] == "legacy_unhashed"
    warning = capsys.readouterr().err.lower()
    assert "legacy" in warning and "training input" in warning
