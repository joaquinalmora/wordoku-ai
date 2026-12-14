import json
import pytest
from wordoku_ai.preprocess import preprocess_jsonl
from wordoku_ai.split import write_splits, load_examples
from wordoku_ai.mine_failures import write_augmented_splits


def test_source_leakage_through_mining_and_training(tmp_path):
    from wordoku_ai.train import train_from_splits

    examples = tmp_path / "examples.jsonl"
    preprocess_jsonl("data/raw/sample_levels.jsonl", examples)
    splits = tmp_path / "splits"
    write_splits(examples, splits, seed=7)
    parent = load_examples(splits / "val.jsonl")[0]
    mined = tmp_path / "mined.jsonl"
    synthetic = dict(parent, puzzle_id="alias", source_puzzle_id=parent["puzzle_id"])
    mined.write_text(json.dumps(synthetic) + "\n")
    with pytest.raises(ValueError, match="train"):
        write_augmented_splits(splits, mined, tmp_path / "bad")
    with (splits / "train.jsonl").open("a") as out:
        out.write(mined.read_text())
    with pytest.raises(ValueError, match="overlap"):
        train_from_splits(splits, model_path=tmp_path / "model.json", epochs=1)
    with examples.open("a") as out:
        out.write(mined.read_text())
    write_splits(examples, splits, seed=7)
    assert synthetic in load_examples(splits / "val.jsonl")
    (splits / "test.jsonl").unlink()
    report = train_from_splits(splits, model_path=tmp_path / "model.json", epochs=1)
    assert set(report["accuracy"]) == {"train", "val"}


def test_seeded_generator_unique_and_disjoint():
    from wordoku_ai.generate import generate, solutions, fingerprints

    first = list(generate(5, 32, set()))
    assert list(generate(5, 32, set())) == first
    excluded = {key for r in first for key in fingerprints(r)}
    for record in generate(5, 32, excluded.copy()):
        assert not excluded.intersection(fingerprints(record))
        assert list(solutions(record["puzzle"]["cells"])) == [record["solution"]["cells"]]


def test_pinned_inputs_detect_edits_and_writes_are_exclusive(tmp_path):
    from wordoku_ai.benchmark import artifact, verified, write_once

    path = tmp_path / "frozen.json"
    write_once(path, {"width": 8})
    ref = artifact(path)
    with pytest.raises(FileExistsError):
        write_once(path, {"width": 4})
    assert verified(ref) == path
    path.write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        verified(ref)


def test_final_scoring_cannot_be_reentered(tmp_path):
    from wordoku_ai import benchmark

    claimed = tmp_path / "test.json"
    claimed.write_text("partial run")
    with pytest.raises(FileExistsError):
        benchmark.final_test(tmp_path)
    assert claimed.read_text() == "partial run"


def test_released_inputs_and_receipt_agree():
    from wordoku_ai.benchmark import MANIFEST, load_manifest, read, verified, check_disjoint
    from wordoku_ai.data import load_jsonl

    manifest = load_manifest()
    receipt = read(MANIFEST.with_name("receipt.json"))
    log = read(verified(receipt["test"]))
    assert log["manifest"] == receipt["manifest"]
    validation = read(verified(manifest["validation"]))
    assert validation["checkpoints"][validation["selected"]] == manifest["checkpoint"]
    for ref in [*validation["checkpoints"].values(), *manifest["logs"].values()]:
        verified(ref)
    val = verified(manifest["validation_data"])
    clean = load_manifest("experiments/clean/manifest.json")
    assert verified(clean["validation_data"]).read_bytes() == val.read_bytes()
    assert list(load_jsonl(verified(manifest["demo"]))) == list(load_jsonl(val))[:8]
    final = list(load_jsonl(verified(manifest["test_data"])))
    check_disjoint(final, [val])
    ids = {row["id"] for row in final}
    assert len(ids) == len(final) == manifest["test"]["count"]
    assert set(log["results"]) == {spec["name"] for spec in manifest["configs"]}
    for row in log["results"].values():
        assert set(row["misses"]) <= ids
        assert len(ids - set(row["misses"])) == row["solved_count"]


def test_binding_budgets_at_same_width_and_per_puzzle_records():
    pytest.importorskip("torch")
    from wordoku_ai.benchmark import plan, evaluate_suite
    from wordoku_ai.data import load_jsonl

    configs = [
        c for c in plan([]) if c["policy"] == "uniform" and c["settings"].get("beam_width") == 8
    ]
    data = list(load_jsonl("experiments/clean/demo.jsonl"))
    results = evaluate_suite(data, configs, {})
    assert sum(bool(r["status_counts"].get("max_nodes")) for r in results.values()) >= 2
    for row in results.values():
        assert sum(r["branch_decisions"] for r in row["records"]) == row["branch_decisions"]


def test_run_directory_must_be_new(tmp_path):
    from wordoku_ai.retrain import retrain

    stale = tmp_path / "data" / "validation.jsonl"
    stale.parent.mkdir()
    stale.write_text("old validation")
    with pytest.raises(FileExistsError):
        retrain(tmp_path)
    assert stale.read_text() == "old validation"


def test_mismatched_training_code_rejected_before_validation(tmp_path):
    from wordoku_ai.benchmark import validate

    (tmp_path / "training_sources.json").write_text('{"solve_eval":"old code"}')
    with pytest.raises(ValueError, match="source"):
        validate(tmp_path)


def test_validation_rejects_empty_inputs_and_unbound_checkpoints(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from wordoku_ai import benchmark as b
    from wordoku_ai.generate import write_benchmark
    import shutil

    run = tmp_path / "run"
    data = run / "data"
    data.mkdir(parents=True)
    monkeypatch.setattr(b, "VALIDATION", dict(seed=802, count=8))
    write_benchmark(data / "validation.jsonl", **b.VALIDATION, sources=[])
    for name in ("train.jsonl", "val.jsonl", "misses.jsonl", "augmented/train.jsonl"):
        (data / name).parent.mkdir(exist_ok=True)
        (data / name).touch()
    for k in ("base", "augmented"):
        shutil.copyfile(f"experiments/clean/{k}.pt", run / f"{k}.pt")
        b.write_once(run / f"{k}.json", dict(status="complete", counts={"train": 1, "val": 1}))
    b.write_once(run / "mining.json", {})
    b.write_once(run / "training_sources.json", b.sources())
    with pytest.raises(ValueError, match="training|provenance"):
        b.validate(run)
    assert not (run / "validation.json").exists()


@pytest.fixture
def trained_run(tmp_path, monkeypatch):
    from wordoku_ai import benchmark

    monkeypatch.setattr(benchmark, "EXTERNAL_HISTORY", tmp_path / "history")
    return make_training_run(tmp_path, monkeypatch)


def make_training_run(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from wordoku_ai import retrain as t, benchmark as b
    from pathlib import Path

    raw = Path("data/raw/sample_levels.jsonl")
    original = tmp_path / "original"
    original.mkdir()
    preprocess_jsonl(raw, original / "train.jsonl")
    (original / "val.jsonl").touch()
    monkeypatch.setattr(t, "RAW", raw)
    monkeypatch.setattr(t, "ORIGINAL", original)
    monkeypatch.setitem(t.TRAIN, "epochs", 1)
    monkeypatch.setitem(t.TRAIN, "hidden_size", 16)
    monkeypatch.setitem(t.VALIDATION, "count", 8)
    monkeypatch.setitem(t.VALIDATION, "seed", 802)
    monkeypatch.setattr(b, "TEST_COUNT", 3)
    run = tmp_path / "run"
    t.retrain(run)
    return run


@pytest.mark.parametrize(
    "target", ["data/train.jsonl", "data/augmented/val.jsonl", "base.pt", "augmented.json"]
)
def test_validation_rejects_substitutions(trained_run, target):
    from wordoku_ai import benchmark as b
    import shutil

    path = trained_run / target
    if target.endswith(".pt"):
        shutil.copyfile("experiments/clean/base.pt", path)
    elif target.endswith(".json"):
        path.write_text('{"status":"complete","counts":{"train":1,"val":1}}')
    else:
        path.write_text("")
    with pytest.raises(ValueError, match="hash|training|provenance"):
        b.validate(trained_run)
    assert not (trained_run / "validation.json").exists()


def test_freeze_rejects_training_data_changed_after_validation(trained_run):
    from wordoku_ai import benchmark as b

    b.validate(trained_run)
    (trained_run / "data/misses.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="hash|training"):
        b.freeze(trained_run, test_seed=803)
    assert not (trained_run / "selection.json").exists()


def test_new_fit_freezes_and_scores_only_the_small_fixture(trained_run):
    from wordoku_ai import benchmark as b
    from wordoku_ai.data import load_jsonl

    run = trained_run
    b.validate(run)
    b.freeze(run, test_seed=803)
    m = b.load_manifest(run / "manifest.json")
    assert m["test"] == {"seed": 803, "count": 3}
    assert m["checkpoint_provenance"] == "input_hash_recorded"
    assert m["training_sources"] == m["sources"]
    assert len(list(load_jsonl(b.verified(m["demo"])))) == 8
    assert "data/processed/clean/benchmark.jsonl" in {ref["path"] for ref in m["excluded"]}
    b.final_test(run)
    with pytest.raises(FileExistsError):
        b.final_test(run)
    import gzip

    for row in b.read(run / "test.json")["results"].values():
        with gzip.open(b.verified(row["records_file"]), "rt") as f:
            records = [json.loads(line) for line in f]
        assert len(records) == 3
        assert max(r["solve_seconds"] for r in records) == row["p95_solve_seconds"]


def test_all_published_aggregates_reconstruct_from_individual_runs():
    import gzip
    import math
    from wordoku_ai.benchmark import MANIFEST, load_manifest, verified, read
    from wordoku_ai.data import load_jsonl

    m = load_manifest()
    assert m["training_sources"] == m["sources"]
    assert m["sources"] == read(verified(m["validation"]))["sources"]
    assert m["sources"] == read(verified(m["selection"]))["sources"]
    receipt = read(MANIFEST.with_name("receipt.json"))
    for dataset, log in [
        (m["validation_data"], m["validation"]),
        (m["test_data"], receipt["test"]),
    ]:
        ids = [r["id"] for r in load_jsonl(verified(dataset))]
        for row in read(verified(log))["results"].values():
            with gzip.open(verified(row["records_file"]), "rt") as f:
                records = [json.loads(line) for line in f]
            assert [r["id"] for r in records] == ids
            assert [r["id"] for r in records if not r["solved"]] == row["misses"]
            for key in ["branch_decisions", "branch_correct", "forced_moves"]:
                assert sum(r[key] for r in records) == row[key]
            for key in ["model_calls", "nodes_expanded"]:
                assert sum(r[key] for r in records) == row["total_" + key]
            times = sorted(r["solve_seconds"] for r in records)
            assert times[math.ceil(0.95 * len(times)) - 1] == row["p95_solve_seconds"]


def test_private_data_ignored_for_future_run_directories():
    import subprocess

    paths = [
        "experiments/next/data/train.jsonl",
        "experiments/next/data/augmented/val.jsonl",
        "experiments/next/data/misses.jsonl",
        "experiments/next/data/validation.jsonl",
        "experiments/group/next/data/train.jsonl",
        "runs/next/data/augmented/train.jsonl",
        "next/data/train.jsonl",
    ]
    public = [
        "experiments/pruned/data/benchmark.jsonl",
        "experiments/pruned/data/validation.jsonl",
        "experiments/next/manifest.json",
        "data/raw/sample_levels.jsonl",
    ]
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", *paths, *public], text=True, capture_output=True
    )
    assert result.returncode in (0, 1), result.stderr
    assert result.stdout.splitlines() == paths


def test_inputs_already_pinned_when_each_fit_starts(tmp_path, monkeypatch):
    from wordoku_ai import retrain as t, benchmark as b

    pytest.importorskip("torch")
    call = t.train_torch_from_splits
    seen = []

    def inspect_inputs(directory, **kwargs):
        name = kwargs["model_path"].stem
        record = tmp_path / "run" / f"{name}.inputs.json"
        assert record.is_file()
        inputs = b.read(record)["files"]
        assert b.verified(inputs["raw"]) == t.RAW
        for split in ["train", "val"]:
            assert b.verified(inputs[split]) == directory / f"{split}.jsonl"
        assert kwargs["training_inputs_sha256"] == b.digest(record)
        seen.append(name)
        return call(directory, **kwargs)

    monkeypatch.setattr(t, "train_torch_from_splits", inspect_inputs)
    make_training_run(tmp_path, monkeypatch)
    assert seen == ["base", "augmented"]


@pytest.mark.parametrize("has_validation", [False, True])
def test_freeze_rejects_validation_copied_from_another_run(
    trained_run, tmp_path, monkeypatch, has_validation
):
    import shutil
    from wordoku_ai import benchmark as b

    if has_validation:
        b.validate(trained_run)
    other = tmp_path / "other"
    other.mkdir()
    donor = make_training_run(other, monkeypatch)
    b.validate(donor)
    shutil.copyfile(donor / "validation.json", trained_run / "validation.json")
    with pytest.raises(ValueError, match="validation|training receipt"):
        b.freeze(trained_run, test_seed=803)
    for name in ("demo.jsonl", "selection.json", "data/benchmark.jsonl", "manifest.json"):
        assert not (trained_run / name).exists()


def test_freeze_rejects_foreign_training_receipt_with_matching_validation_receipt(
    mini_project, tmp_path, monkeypatch
):
    from wordoku_ai import benchmark as b

    run = make_training_run(mini_project, monkeypatch)
    donor = make_training_run(tmp_path, monkeypatch)
    b.validate(run)
    path = run / "validation.json"
    validation = b.read(path)
    validation["training_receipt"] = b.artifact(donor / "training_receipt.json")
    path.write_text(json.dumps(validation))
    (run / "validation_receipt.json").write_text(json.dumps(b.artifact(path)))
    with pytest.raises(ValueError, match="training receipt"):
        b.freeze(run, test_seed=803)
    assert not (run / "selection.json").exists()


@pytest.mark.parametrize("field", ["data", "checkpoints", "results"])
def test_freeze_rejects_foreign_validation_references(trained_run, field, tmp_path):
    import shutil
    from wordoku_ai import benchmark as b

    b.validate(trained_run)
    path = trained_run / "validation.json"
    validation = b.read(path)
    ref = {
        "data": validation["data"],
        "checkpoints": validation["checkpoints"]["base"],
        "results": validation["results"]["base-beam8"]["records_file"],
    }[field]
    copy = shutil.copyfile(ref["path"], tmp_path / "foreign")
    ref.update(b.artifact(copy))
    path.write_text(json.dumps(validation))
    with pytest.raises(ValueError, match="validation|hash"):
        b.freeze(trained_run, test_seed=803)
    assert not (trained_run / "selection.json").exists()


@pytest.fixture
def mini_project(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace

    project = tmp_path / "project"
    (project / "data/raw").mkdir(parents=True)
    shutil.copy("data/raw/sample_levels.jsonl", project / "data/raw")
    clean = project / "data/processed/clean"
    clean.mkdir(parents=True)
    for name in ("validation.jsonl", "benchmark.jsonl"):
        (clean / name).touch()
    monkeypatch.chdir(project)
    # Only the revision lookup needs a Git checkout.
    monkeypatch.setattr(
        "wordoku_ai.benchmark.subprocess", SimpleNamespace(check_output=lambda *a, **kw: "fixture")
    )
    return project


def test_freeze_allows_shared_validation_but_excludes_boards_from_test(
    mini_project, tmp_path, monkeypatch
):
    import shutil
    from wordoku_ai import benchmark as b
    from wordoku_ai.data import load_jsonl
    from wordoku_ai.generate import write_benchmark

    run = make_training_run(mini_project, monkeypatch)
    b.validate(run)
    # Like clean and pruned, both runs use byte-identical validation boards.
    shared = tmp_path / "earlier-validation.jsonl"
    shutil.copyfile(run / "data/validation.jsonl", shared)
    extra = tmp_path / "other-boards.jsonl"
    write_benchmark(extra, seed=803, count=1, sources=[])
    b.freeze(run, test_seed=803, exclude=[shared, extra])
    manifest = b.load_manifest(run / "manifest.json")
    assert b.artifact(shared) in manifest["excluded"]
    assert b.artifact(extra) in manifest["excluded"]
    b.check_disjoint(load_jsonl(b.verified(manifest["test_data"])), [shared, extra])


@pytest.mark.parametrize("seed", [None, 20261215, 20261216, -20261215, -20261216])
def test_freeze_rejects_missing_or_consumed_seed_before_opening_run(tmp_path, seed):
    from wordoku_ai import benchmark as b

    with pytest.raises(ValueError, match="seed"):
        b.freeze(tmp_path, test_seed=seed)
    assert not list(tmp_path.iterdir())


def test_freeze_cli_requires_test_seed(tmp_path, capsys):
    from wordoku_ai import benchmark as b

    with pytest.raises(SystemExit) as error:
        b.main(["freeze", "--run-dir", str(tmp_path)])
    assert error.value.code == 2
    assert "--test-seed" in capsys.readouterr().err


def test_custom_run_boards_excluded_from_validation_and_test(mini_project, monkeypatch):
    from pathlib import Path
    from wordoku_ai import benchmark as b
    from wordoku_ai.data import load_jsonl
    from wordoku_ai.generate import write_benchmark

    old_test = Path("runs/custom/data/benchmark.jsonl")
    old_val = Path("experiments/group/prior/data/validation.jsonl")
    for path, seed in ((old_test, 802), (old_val, 803)):
        path.parent.mkdir(parents=True)
        write_benchmark(path, seed=seed, count=1, sources=[])

    run = make_training_run(mini_project, monkeypatch)
    b.check_disjoint(load_jsonl(run / "data/validation.jsonl"), [old_test])
    b.validate(run)
    b.freeze(run, test_seed=803)
    excluded = {Path(ref["path"]).resolve() for ref in b.read(run / "selection.json")["excluded"]}
    assert {old_test.resolve(), old_val.resolve()} <= excluded
    b.check_disjoint(load_jsonl(run / "data/benchmark.jsonl"), [old_test, old_val])


@pytest.mark.parametrize("release", ["clean", "pruned"])
def test_released_checkpoint_provenance_is_explicit(release):
    from pathlib import Path
    from wordoku_ai.benchmark import load_manifest

    manifest = load_manifest(Path("experiments") / release / "manifest.json")
    assert manifest["checkpoint_provenance"] == "legacy_unhashed"


def test_external_run_boards_excluded_in_next_project_run(tmp_path, mini_project, monkeypatch):
    from wordoku_ai import benchmark as b
    from wordoku_ai.data import load_jsonl

    external = tmp_path / "outside"
    external.mkdir()
    first = make_training_run(external, monkeypatch)
    b.validate(first)
    b.freeze(first, test_seed=803)
    second = make_training_run(mini_project, monkeypatch)
    b.validate(second)
    b.freeze(second, test_seed=803)
    b.check_disjoint(load_jsonl(second / "data/benchmark.jsonl"), [first / "data/benchmark.jsonl"])
