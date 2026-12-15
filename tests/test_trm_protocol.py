import pytest

pytest.importorskip("torch")


@pytest.mark.parametrize("seed", [20261218, -20261218, 20261217, -20261217])
def test_trm_seeds_unavailable_for_other_benchmarks(tmp_path, seed):
    from wordoku_ai.benchmark import freeze

    with pytest.raises(ValueError, match="seed"):
        freeze(tmp_path, test_seed=seed)


def test_history_includes_custom_runs_and_frozen_boards(monkeypatch, tmp_path):
    from wordoku_ai.trm_data import history

    monkeypatch.chdir(tmp_path)
    for path in (
        "data/raw/x.jsonl",
        "other/run/data/benchmark.jsonl",
        "old/data/validation.jsonl",
    ):
        p = tmp_path / path
        p.parent.mkdir(parents=True)
        p.touch()
    assert {str(p) for p in history()} >= {
        "data/raw/x.jsonl",
        "old/data/validation.jsonl",
        "other/run/data/benchmark.jsonl",
        "experiments/pruned/data/benchmark.jsonl",
        "experiments/pruned/data/validation.jsonl",
        "data/processed/clean/benchmark.jsonl",
    }


def test_training_stops_and_resumes_on_signal_or_deadline(
    tmp_path, monkeypatch, capsys
):
    import signal
    import numpy as np
    from wordoku_ai import trm_train as t

    t.torch.set_num_threads(1)
    arrays = [np.full((4, 2, 81), 2, dtype=np.uint8)] * 2
    monkeypatch.setattr(t, "BATCH", 2)
    monkeypatch.setattr(t, "EXPORT", 2)
    monkeypatch.setattr(t, "SAVE", 1)
    original = t.Trainer.update

    def stop_after_first(self):
        loss = original(self)
        if self.step == 1:
            signal.raise_signal(signal.SIGTERM)
        return loss

    monkeypatch.setattr(t.Trainer, "update", stop_after_first)
    with pytest.raises(SystemExit) as stopped:
        t.fit(tmp_path, arrays, "cpu", "id", 4, lambda: False)
    assert stopped.value.code == 75
    assert "SIGTERM" in capsys.readouterr().err
    assert t.load(tmp_path / "state.pt")["adam"]["count"] == 1
    assert not (tmp_path / "results.json").exists()
    with pytest.raises(SystemExit) as stopped:
        t.fit(tmp_path, arrays, "cpu", "id", 4, lambda: True)
    assert stopped.value.code == 75
    assert "deadline" in capsys.readouterr().err
    assert t.load(tmp_path / "state.pt")["adam"]["count"] == 1
    t.fit(tmp_path, arrays, "cpu", "id", 4, lambda: False)
    assert set(t.read(tmp_path / "results.json")["exports"]) == {"ema-2.pt", "ema-4.pt"}
    assert not list(tmp_path.glob("*.tmp"))


def test_bundle_whitelist_and_integrity(tmp_path, monkeypatch):
    import tarfile
    import numpy as np
    from wordoku_ai import trm_train as t
    from wordoku_ai import trm_data

    data = tmp_path / "data"
    data.mkdir()
    (data / "benchmark.jsonl").write_text("private")
    (tmp_path / "released.pt").write_text("private")
    monkeypatch.setattr(t, "SHAPE", (3, 32, 81))
    monkeypatch.setattr(
        t,
        "PINS",
        f"numpy=={np.__version__}\ntorch=={t.torch.__version__.split('+')[0]}\n",
    )
    for name in t.ARRAYS:
        np.save(data / name, np.full(t.SHAPE, 3, dtype=np.uint8))
    monkeypatch.setattr(trm_data, "verify_data", lambda _: None)
    (tmp_path / "data.json").write_text("{}")
    archive = t.package(tmp_path)
    out = tmp_path / "bundle"
    with tarfile.open(archive) as f:
        assert set(f.getnames()) == {
            "wordoku_ai/trm_train.py",
            "wordoku_ai/trm_model.py",
            "wordoku_ai/__init__.py",
            "config.json",
            "requirements.txt",
            "run_gpu.sh",
            "inputs.npy",
            "labels.npy",
            "SHA256SUMS",
        }
        f.extractall(out, filter="data")
    t.verify_inputs(out)
    (out / "inputs.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        t.verify_inputs(out)


def test_import_checks_export_identity_hash_and_completeness(tmp_path, monkeypatch):
    from wordoku_ai import trm_train as t, trm_data

    monkeypatch.setattr(trm_data, "verify_data", lambda _: None)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "data.json").write_text("{}")
    t.atomic(
        tmp_path / "bundle.json",
        dict(
            data=t.digest(tmp_path / "data.json"),
            sources=t.source_hashes(),
            inputs="expected",
        ),
    )
    folder = tmp_path / "results"
    folder.mkdir()
    t.atomic(
        folder / "pilot.json",
        dict(
            seconds=10,
            updates_per_second=10,
            remaining_seconds=720,
            budget=5000,
            inputs="expected",
        ),
    )
    path = folder / "results.json"
    result = dict(inputs="expected", budget=5000, exports={})
    t.atomic(path, result)
    with pytest.raises(ValueError, match="incomplete"):
        t.import_results(tmp_path, folder)
    ema = folder / "ema-5000.pt"
    t.atomic(ema, dict(inputs="wrong", step=5000))
    result["exports"][ema.name] = "wrong"
    t.atomic(path, result)
    with pytest.raises(ValueError, match="checksum"):
        t.import_results(tmp_path, folder)
    result["exports"][ema.name] = t.digest(ema)
    t.atomic(path, result)
    with pytest.raises(ValueError, match="wrong EMA"):
        t.import_results(tmp_path, folder)
    t.atomic(
        ema, dict(inputs="expected", step=5000, ema=t.TRM(t.Config()).state_dict())
    )
    result["exports"][ema.name] = t.digest(ema)
    t.atomic(path, result)
    t.import_results(tmp_path, folder)
    assert t.read(tmp_path / "training_receipt.json")["results"] == result


@pytest.fixture
def validated(tmp_path, monkeypatch):
    from wordoku_ai import trm_benchmark as b
    from wordoku_ai.generate import write_benchmark

    val = tmp_path / "validation.jsonl"
    write_benchmark(val, seed=35, count=3, sources=[])
    monkeypatch.setattr(b, "VALIDATION", val)
    monkeypatch.setattr(b, "VALIDATION_COUNT", 3)
    monkeypatch.setattr(b, "TEST", dict(seed=37, count=3))
    file = tmp_path / "scratch.pt"
    file.write_bytes(b"fixture")

    def inputs(run):
        return dict(
            validation=b.artifact(val),
            checkpoints=[dict(step=5000, file=b.artifact(file))],
            released={"fixture": True},
            inputs="fixture",
        )

    monkeypatch.setattr(b, "protocol_inputs", inputs)
    monkeypatch.setattr(b, "load_ema", lambda *_: "scratch")
    monkeypatch.setattr(b, "released_model", lambda: "released")

    def scores(model, records, depths):
        return [dict(depth=d, solved=int(d >= 2), correct_cells=100) for d in depths]

    monkeypatch.setattr(b, "score", scores)
    (tmp_path / "data").mkdir()
    b.validate(tmp_path)
    return b, tmp_path


def test_validate_depths_freeze_and_claim_before_generation(validated, monkeypatch):
    b, run = validated
    validation = b.read(run / "validation.json")
    assert [s["depth"] for s in validation["scratch"]] == [1, 2, 4, 8]
    assert [s["depth"] for s in validation["released"]] == [1, 2, 4, 8, 16]
    b.freeze(run)
    assert not (run / "data/benchmark.jsonl").exists()
    assert b.read(run / "selection.json")["scratch"]["depth"] == 2

    def crash(run, selection):
        assert (run / "test.claim").exists()
        assert b.read(run / "selection_receipt.json") == b.artifact(
            run / "selection.json"
        )
        raise RuntimeError("interrupted")

    monkeypatch.setattr(b, "generate_test", crash)
    with pytest.raises(RuntimeError, match="interrupted"):
        b.final_test(run)
    with pytest.raises(FileExistsError):
        b.final_test(run)


def test_modified_validation_blocks_freeze(validated):
    b, run = validated
    (run / "validation.json").write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        b.freeze(run)
    assert not (run / "selection.json").exists()


@pytest.mark.parametrize("name", ["selection.json", "scratch.pt", "validation.jsonl"])
def test_drift_blocks_claim(validated, name):
    b, run = validated
    b.freeze(run)
    (run / name).write_text("{}")
    with pytest.raises(ValueError):
        b.final_test(run)
    assert not (run / "test.claim").exists()


def test_prior_board_seed_collision_blocks_reservation(tmp_path):
    from wordoku_ai import trm_benchmark as b
    from wordoku_ai.generate import write_benchmark

    p = tmp_path / "old.jsonl"
    write_benchmark(p, seed=87, count=1, sources=[])
    with pytest.raises(ValueError, match="seed"):
        b.check_seed([p], -87)


def test_pilot_rejects_budget_drift_and_naive_deadline(tmp_path):
    from datetime import datetime
    from wordoku_ai import trm_train as t

    with pytest.raises(ValueError, match="deadline"):
        t.train(tmp_path, datetime(2030, 1, 1))
    report = dict(
        seconds=10,
        updates_per_second=10,
        remaining_seconds=720,
        budget=10000,
        inputs="id",
    )
    with pytest.raises(ValueError, match="budget"):
        t.check_pilot(report, "id")


def test_version_keys_match_letter_invariant_exclusions():
    from wordoku_ai.generate import generate, fingerprints
    from wordoku_ai.trm_data import arrays, version_keys

    row = next(generate(1, 7654, set()))
    puzzle, label = arrays([row], 99)
    assert (next(version_keys(puzzle)), next(version_keys(label))) == fingerprints(row)[
        1:
    ]


def test_scoring_includes_given_errors_in_exact_count(monkeypatch):
    from wordoku_ai import trm_benchmark as b
    from wordoku_ai.generate import generate

    records = list(generate(2, 1234, set()))
    expected = b.torch.from_numpy(b.encode(records, "solution"))
    first = expected.clone()
    given = next(
        i for i, x in enumerate(records[0]["puzzle"]["cells"]) if x is not None
    )
    first[0, given] = 1
    monkeypatch.setattr(b, "predict", lambda *args: {1: first, 2: expected})
    early, late = b.score(None, records, [1, 2])
    assert early["correct_blanks"] == early["blanks"]
    assert early["solved"] == 1 and early["misses"] == [records[0]["id"]]
    assert late["solved"] == 2 and late["correct_cells"] == 162


def test_pruned_comparison_preserves_tokens_and_frozen_depth(monkeypatch):
    from experiments.pruned import compare_solvers as harness
    from experiments.trm_wordoku_01 import compare_pruned
    from wordoku_ai.generate import generate
    from wordoku_ai.trm_data import encode
    import torch

    record = next(generate(1, 1234, set()))
    board, key = harness.decode(record)
    answer = torch.from_numpy(encode([record], "solution"))

    def predict(model, puzzles, depths):
        assert depths == [4]
        assert puzzles.tolist() == encode([record], "puzzle").tolist()
        return {4: answer}

    monkeypatch.setattr(compare_pruned, "predict", predict)
    assert compare_pruned.solve(None, board, 4) == key
    answer[0, 0] = 1
    assert compare_pruned.solve(None, board, 4) == "." + key[1:]


def test_package_wont_invalidate_imported_training_receipt(tmp_path):
    from wordoku_ai import trm_train as t

    (tmp_path / "training_receipt.json").touch()
    with pytest.raises(FileExistsError, match="imported"):
        t.package(tmp_path)


def test_history_excludes_only_the_current_final_benchmark(tmp_path, monkeypatch):
    from pathlib import Path
    from wordoku_ai.trm_data import history

    monkeypatch.chdir(tmp_path)
    run = tmp_path / "nested/current"
    own = Path("nested/current/data/benchmark.jsonl")
    other = Path("nested/older/data/benchmark.jsonl")
    validation = own.with_name("validation.jsonl")
    for path in (own, other, validation):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert own not in history(run)
    assert {other, validation} <= set(history(run))
    assert own in history(other.parent.parent)


@pytest.fixture
def tiny_training(monkeypatch):
    from wordoku_ai import trm_train as t
    from wordoku_ai.trm_model import Config

    t.torch.set_num_threads(1)
    config = Config(hidden_size=8, layers=1, h_cycles=1, l_cycles=1, halt_max_steps=2)
    monkeypatch.setattr(t, "Config", lambda: config)
    monkeypatch.setattr(t, "BATCH", 2)
    monkeypatch.setattr(t, "SAVE", 1)
    monkeypatch.setattr(t, "EXPORT", 2)
    monkeypatch.setattr(t, "SEED", 7301)
    return t


@pytest.mark.parametrize("damage", ["missing", "changed", "intact"])
def test_resume_checks_all_earlier_exports_before_updates(
    tmp_path, tiny_training, damage
):
    import numpy as np

    t = tiny_training
    arrays = [np.full((4, 1, 81), token, dtype=np.uint8) for token in (1, 2)]
    ticks = iter([False] * 5 + [True])
    with pytest.raises(SystemExit) as stopped:
        t.fit(tmp_path, arrays, "cpu", "id", 6, lambda: next(ticks))
    assert stopped.value.code == 75
    checkpoint = tmp_path / "state.pt"
    before = t.digest(checkpoint)
    assert t.load(checkpoint)["adam"]["count"] == 5
    first = tmp_path / "ema-2.pt"
    if damage == "intact":
        t.fit(tmp_path, arrays, "cpu", "id", 6, lambda: False)
        assert t.read(tmp_path / "results.json")["exports"] == {
            f"ema-{i}.pt": t.digest(tmp_path / f"ema-{i}.pt") for i in (2, 4, 6)
        }
        return
    if damage == "missing":
        first.rename(tmp_path / "missing.pt")
    else:
        # The modified file still loads and has the correct step and input ID.
        state = t.load(first)
        state["ema"]["embed_tokens"].add_(1)
        t.atomic(first, state)
    with pytest.raises((ValueError, FileNotFoundError), match="ema-2.pt"):
        t.fit(
            tmp_path,
            arrays,
            "cpu",
            "id",
            6,
            lambda: pytest.fail("entered training loop before checking exports"),
        )
    assert t.digest(checkpoint) == before
    assert not (tmp_path / "results.json").exists()


@pytest.mark.parametrize(
    "changes",
    [
        dict(seconds=-10, updates_per_second=-10, budget=-10000),
        dict(seconds=0),
        dict(seconds=float("nan")),
        dict(seconds=float("inf")),
        dict(updates_per_second=0),
        dict(updates_per_second=float("inf")),
        dict(remaining_seconds=0),
        dict(remaining_seconds=float("nan")),
        dict(remaining_seconds=float("inf")),
        dict(budget=0),
        dict(budget=4999),
        dict(budget=-5000),
        dict(budget=float("inf")),
    ],
)
def test_invalid_pilot_cannot_authorize_training_or_import(changes):
    from wordoku_ai import trm_train as t

    report = dict(
        inputs="id",
        seconds=10,
        updates_per_second=10,
        remaining_seconds=720,
        budget=5000,
    )
    with pytest.raises(ValueError, match="pilot"):
        t.check_pilot(report | changes, "id")


def make_frozen_cohorts():
    from pathlib import Path
    from wordoku_ai.generate import write_benchmark
    from wordoku_ai.retrain import artifact, write_once

    for name, seed in (("clean", 7310), ("pruned", 7320)):
        folder = Path("experiments") / name
        folder.mkdir(parents=True)
        data = Path("data/processed/clean") if name == "clean" else folder / "data"
        data.mkdir(parents=True)
        val, test = data / "validation.jsonl", data / "benchmark.jsonl"
        write_benchmark(val, seed=seed, count=2, sources=[])
        write_benchmark(test, seed=seed + 1, count=2, sources=[val])
        manifest = folder / "manifest.json"
        write_once(
            manifest,
            dict(validation_data=artifact(val), test_data=artifact(test), excluded=[]),
        )
        write_once(folder / "receipt.json", dict(manifest=artifact(manifest)))


def make_tiny_release(cache, config):
    """Write a small F32 safetensors file so the real offline loader runs in CI."""
    from dataclasses import asdict
    import json
    from wordoku_ai.trm_model import TRM
    from wordoku_ai.retrain import digest, write_once

    cache.mkdir(parents=True)
    write_once(cache / "config.json", dict(**asdict(config), num_heads=1, mlp_t=True))
    header, data = {}, bytearray()
    for key, tensor in TRM(config).state_dict().items():
        start = len(data)
        data.extend(tensor.numpy().tobytes())
        header[key] = dict(
            dtype="F32", shape=list(tensor.shape), data_offsets=[start, len(data)]
        )
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    (cache / "model.safetensors").write_bytes(
        len(encoded).to_bytes(8, "little") + encoded + data
    )
    return {name: digest(cache / name) for name in ("config.json", "model.safetensors")}


def test_tiny_cpu_run_through_one_shot_receipt(tmp_path, monkeypatch, tiny_training):
    import tarfile
    from wordoku_ai import trm_benchmark as b, trm_data as d

    t = tiny_training
    monkeypatch.chdir(tmp_path)
    make_frozen_cohorts()
    monkeypatch.setattr(d, "COUNT", 3)
    monkeypatch.setattr(d, "TRAIN_SEED", t.SEED)
    monkeypatch.setattr(d, "VALIDATION_COUNT", 2)
    monkeypatch.setattr(b, "VALIDATION_COUNT", 2)
    monkeypatch.setattr(b, "TEST", dict(seed=7330, count=3))
    monkeypatch.setattr(b, "RELEASE", make_tiny_release(b.CACHE, t.Config()))
    monkeypatch.setattr(b, "EXPORT", t.EXPORT)
    monkeypatch.setattr(t, "SHAPE", (d.COUNT, d.VERSIONS, 81))
    monkeypatch.setattr(
        t,
        "PINS",
        f"numpy=={t.np.__version__}\ntorch=={t.torch.__version__.split('+')[0]}\n",
    )

    run = tmp_path / "trial"
    d.prepare(run)
    original = d.verify_data(run)
    package = tmp_path / "unpacked"
    with tarfile.open(t.package(run)) as archive:
        archive.extractall(package, filter="data")
    arrays, inputs = t.verify_inputs(package)
    # Only the GPU timing measurements are synthetic. Run real CPU updates.
    results = package / "results"
    results.mkdir()
    pilot = dict(
        inputs=inputs,
        seconds=100,
        updates_per_second=1,
        remaining_seconds=t.RESERVE + 5,
        budget=4,
    )
    t.atomic(results / "pilot.json", pilot)
    t.fit(results, arrays, "cpu", inputs, t.check_pilot(pilot, inputs), lambda: False)
    t.import_results(run, results)
    b.validate(run)
    validation = b.checked_receipt(run, "validation")
    assert {s["step"] for s in validation["scratch"]} == {2, 4}
    assert validation["protocol"]["training"] == b.artifact(
        run / "training_receipt.json"
    )
    b.freeze(run)
    selection = b.checked_receipt(run, "selection")
    assert selection["validation"] == b.artifact(run / "validation.json")
    assert not (run / "data/benchmark.jsonl").exists()

    b.final_test(run)
    receipt = b.read(run / "receipt.json")
    assert receipt["selection"] == b.artifact(run / "selection.json")
    report = b.read(b.verified(receipt["test"]))
    assert b.read(b.verified(report["claim"]))["selection"] == receipt["selection"]
    boards = list(d.load_jsonl(b.verified(report["data"])))
    assert len(boards) == 3 and all(r["generation"]["seed"] == 7330 for r in boards)
    d.check_disjoint(
        boards,
        [b.verified(ref) for ref in [*original["excluded"], original["originals"]]],
    )
    for name in ("scratch", "released"):
        score = report["results"][name]
        assert score["depth"] == selection[name]["depth"]
        assert score["solved"] + len(score["misses"]) == score["count"] == 3
        assert score["elapsed_seconds"] > 0
        assert score["mean_ms"] == pytest.approx(score["elapsed_seconds"] * 1000 / 3)
    with pytest.raises(FileExistsError, match="already started"):
        b.final_test(run)
    assert b.read(run / "receipt.json") == receipt
    assert d.verify_data(run) == original
    assert b.protocol_inputs(run) == selection["protocol"]
    other = tmp_path / "other/data/benchmark.jsonl"
    other.parent.mkdir(parents=True)
    other.touch()
    with pytest.raises(ValueError, match="exclusions"):
        d.verify_data(run)


def test_resume_refuses_unrecorded_export_checksum(tmp_path, tiny_training):
    import numpy as np

    t = tiny_training
    arrays = [np.full((4, 1, 81), token, dtype=np.uint8) for token in (1, 2)]
    ticks = iter([False, False, True])
    with pytest.raises(SystemExit) as stopped:
        t.fit(tmp_path, arrays, "cpu", "id", 4, lambda: next(ticks))
    assert stopped.value.code == 75
    checkpoint = tmp_path / "state.pt"
    state = t.load(checkpoint)
    state["exports"] = {}
    t.atomic(checkpoint, state)
    with pytest.raises(ValueError, match="export"):
        t.fit(tmp_path, arrays, "cpu", "id", 4, lambda: False)
    assert not (tmp_path / "ema-4.pt").exists()


def test_import_rejects_negative_pilot_with_empty_exports(tmp_path, monkeypatch):
    from wordoku_ai import trm_train as t, trm_data

    monkeypatch.setattr(trm_data, "verify_data", lambda _: None)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "data.json").write_text("{}")
    t.atomic(
        tmp_path / "bundle.json",
        dict(
            data=t.digest(tmp_path / "data.json"),
            sources=t.source_hashes(),
            inputs="id",
        ),
    )
    results = tmp_path / "results"
    results.mkdir()
    t.atomic(
        results / "pilot.json",
        dict(
            inputs="id",
            seconds=-10,
            updates_per_second=-10,
            remaining_seconds=720,
            budget=-10000,
        ),
    )
    t.atomic(results / "results.json", dict(inputs="id", budget=-10000, exports={}))
    with pytest.raises(ValueError, match="pilot"):
        t.import_results(tmp_path, results)
    assert not (tmp_path / "training_receipt.json").exists()
    assert not (tmp_path / "artifacts/exports").exists()


@pytest.mark.parametrize("checkpoint", ["missing", "older"])
def test_unmatched_exports_never_get_overwritten(tmp_path, tiny_training, checkpoint):
    t = tiny_training
    arrays = [t.np.full((4, 1, 81), token, dtype=t.np.uint8) for token in (1, 2)]
    t.atomic(
        tmp_path / "pilot.json",
        dict(
            inputs="id",
            seconds=100,
            updates_per_second=1,
            remaining_seconds=t.RESERVE + 5,
            budget=4,
        ),
    )
    state = tmp_path / "state.pt"
    if checkpoint == "older":
        trainer = t.Trainer(arrays, "cpu", batch=2, warmup=1)
        trainer.update()
        trainer.save(state, "id", 4)
    orphan = tmp_path / "ema-2.pt"
    orphan.write_bytes(b"previous training")
    before = {p.name: t.digest(p) for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="export.*checkpoint|checkpoint.*export"):
        t.fit(
            tmp_path,
            arrays,
            "cpu",
            "id",
            4,
            lambda: pytest.fail("training began with an orphaned export"),
        )
    assert {p.name: t.digest(p) for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("phase", ["pilot", "training"])
@pytest.mark.parametrize("fault", ["loss", "halt loss", "gradient", "EMA"])
def test_nonfinite_update_stops_before_writes(
    tmp_path, monkeypatch, tiny_training, phase, fault
):
    from wordoku_ai import trm_model as model

    t = tiny_training
    arrays = [t.np.full((4, 1, 81), token, dtype=t.np.uint8) for token in (1, 2)]
    if phase == "training":
        good = t.Trainer(arrays, "cpu", batch=t.BATCH, warmup=2000)
        good.update()
        good.save(tmp_path / "state.pt", "id", 4)
    else:
        # Run the pilot loop on CPU, including its warmup, without a CUDA device.
        trainer = t.Trainer
        monkeypatch.setattr(
            t, "Trainer", lambda data, device, **kwargs: trainer(data, "cpu", **kwargs)
        )
        monkeypatch.setattr(t.torch.cuda, "synchronize", lambda: None)
        monkeypatch.setattr(t.torch.cuda, "get_device_name", lambda: "cpu fixture")
        monkeypatch.setattr(t, "PILOT_WARMUP", 1)
        monkeypatch.setattr(t, "MEASURE", 2)

    calls = []
    original = t.supervise

    def supervise(net, carry):
        calls.append(1)
        loss = original(net, carry)
        if fault == "gradient":
            # Sign SGD would otherwise erase this non-finite gradient.
            net.puzzle_emb.grad.fill_(float("inf"))
        return loss

    monkeypatch.setattr(t, "supervise", supervise)
    if fault in ("loss", "halt loss"):
        module, name = (
            (model, "stablemax_cross_entropy")
            if fault == "loss"
            else (model.F, "binary_cross_entropy_with_logits")
        )
        fn = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, **kw: fn(*a, **kw) + float("nan"))
    elif fault == "EMA":
        update_ema = t.update_ema

        def corrupt(ema, net, rate):
            update_ema(ema, net, rate)
            ema.embed_tokens.fill_(float("inf"))

        monkeypatch.setattr(t, "update_ema", corrupt)

    before = {p.name: t.digest(p) for p in tmp_path.iterdir()}
    reason = "loss" if "loss" in fault else fault
    with pytest.raises(FloatingPointError, match=f"non-finite .*{reason}"):
        if phase == "training":
            t.fit(tmp_path, arrays, "cpu", "id", 4, lambda: False)
        else:
            t.pilot(tmp_path, arrays, "id", lambda: 1000)
    assert len(calls) == 1
    assert {p.name: t.digest(p) for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("with_pilot", [False, True])
def test_train_rejects_orphan_before_pilot_or_fit(
    tmp_path, tiny_training, monkeypatch, with_pilot
):
    from datetime import datetime, timedelta, timezone

    t = tiny_training
    folder = tmp_path / "results"
    folder.mkdir()
    if with_pilot:
        t.atomic(
            folder / "pilot.json",
            dict(
                inputs="id",
                seconds=100,
                updates_per_second=1,
                remaining_seconds=t.RESERVE + 5,
                budget=4,
            ),
        )
    (folder / "ema-2.pt").write_bytes(b"earlier run")
    monkeypatch.setattr(t, "verify_inputs", lambda _: ((), "id"))
    monkeypatch.setattr(t.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(t.torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(t, "Trainer", lambda *a, **kw: pytest.fail("started GPU work"))
    with pytest.raises(ValueError, match="export.*checkpoint|checkpoint.*export"):
        t.train(tmp_path, datetime.now(timezone.utc) + timedelta(hours=1))


def test_interrupted_pilot_reports_retry_exit(
    tmp_path, tiny_training, monkeypatch, capsys
):
    t = tiny_training
    trainer = t.Trainer((), "cpu", batch=2, warmup=1)
    monkeypatch.setattr(t, "Trainer", lambda *args, **kw: trainer)
    with pytest.raises(SystemExit) as stopped:
        t.pilot(tmp_path, (), "id", lambda: 0)
    assert stopped.value.code == 75
    assert "deadline" in capsys.readouterr().err
    assert not (tmp_path / "pilot.json").exists()
