"""Fit the original H256 architecture with new validation and train-only mining."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil

from wordoku_ai.data import load_jsonl
from wordoku_ai.generate import write_benchmark
from wordoku_ai.mine_failures import write_augmented_splits, write_failure_examples
from wordoku_ai.preprocess import preprocess_jsonl
from wordoku_ai.solve_eval import load_torch_predictor
from wordoku_ai.split import training_ids
from wordoku_ai.train_torch import train_torch_from_splits

RAW = Path("data/raw/wordoku-production-15000-20260614.jsonl")
ORIGINAL = Path("data/processed/wordoku-production-15000-20260614_splits")
OUT = Path("experiments/pruned")
TRAIN = dict(
    epochs=20,
    batch_size=256,
    hidden_size=256,
    learning_rate=0.001,
    device_name="cpu",
    seed=0,
    progress=False,
)
VALIDATION = dict(seed=20261214, count=500)


def prior_boards():
    """Find run data at any depth in this checkout, including custom --run-dir paths."""
    clean = Path("data/processed/clean")
    tests = {clean / "benchmark.jsonl"}
    validations = {clean / "validation.jsonl"}
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in {".git", ".venv", "Confidential", "node_modules"}]
        if Path(root).name == "data":
            if "benchmark.jsonl" in files:
                tests.add(Path(root) / "benchmark.jsonl")
            if "validation.jsonl" in files:
                validations.add(Path(root) / "validation.jsonl")
    return tests, validations


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact(path):
    return dict(path=str(path), sha256=digest(path))


def verified(ref):
    path = Path(ref["path"])
    if digest(path) != ref["sha256"]:
        raise ValueError(f"hash mismatch: {path}")
    return path


def write_once(path, payload):
    with Path(path).open("x") as out:
        json.dump(payload, out, indent=2, allow_nan=False)
        out.write("\n")


def read(path):
    return json.loads(Path(path).read_text())


def sources():
    return {
        name: digest(Path(__file__).with_name(name + ".py"))
        for name in (
            "data",
            "generate",
            "preprocess",
            "split",
            "train",
            "train_torch",
            "search",
            "solve_eval",
            "mine_failures",
            "retrain",
            "benchmark",
            "progress",
        )
    }


def fit_files(out, name):
    data = out / "data"
    splits = data if name == "base" else data / "augmented"
    paths = dict(
        raw=RAW,
        train=splits / "train.jsonl",
        val=splits / "val.jsonl",
        validation=data / "validation.jsonl",
        source=out / "training_sources.json",
    )
    if name == "augmented":
        paths.update(base=out / "base.pt", misses=data / "misses.jsonl", mining=out / "mining.json")
    return paths


def fit(out, name, raw):
    paths = fit_files(out, name)
    if any(paths[key].stat().st_size == 0 for key in ("train", "val")):
        raise ValueError("empty training or validation split")
    files = {key: artifact(path) for key, path in paths.items()}
    if files["raw"] != raw:
        raise ValueError("training source data changed during preparation")
    inputs = out / f"{name}.inputs.json"
    write_once(
        inputs,
        dict(name=name, settings=TRAIN, files=files),
    )
    pinned = artifact(inputs)
    checkpoint, log = out / f"{name}.pt", out / f"{name}.json"
    train_torch_from_splits(
        paths["train"].parent,
        model_path=checkpoint,
        run_log_path=log,
        training_inputs_sha256=pinned["sha256"],
        **TRAIN,
    )
    return dict(inputs=pinned, checkpoint=artifact(checkpoint), log=artifact(log))


def verify_fits(out):
    """Verify both pre-fit snapshots and their corresponding completed outputs."""
    import torch

    receipt = out / "training_receipt.json"
    if not receipt.is_file():
        raise ValueError("missing training provenance, run retrain first")
    fits = read(receipt)
    snapshots = {}
    for name in ("base", "augmented"):
        fit = fits[name]
        snapshot = read(verified(fit["inputs"]))
        files = snapshot["files"]
        expected = fit_files(out, name)
        if (
            snapshot["settings"] != TRAIN
            or snapshot["name"] != name
            or files.keys() != expected.keys()
        ):
            raise ValueError(f"wrong training inputs for {name}")
        for key, path in expected.items():
            if verified(files[key]) != path:
                raise ValueError(f"wrong training file for {name}: {key}")
        model = verified(fit["checkpoint"])
        log = read(verified(fit["log"]))
        checkpoint = torch.load(model, map_location="cpu", weights_only=True)
        for output in (checkpoint, log):
            if output.get("training_inputs_sha256") != fit["inputs"]["sha256"]:
                raise ValueError(f"{name} output does not match training inputs")
        if (
            log["status"] != "complete"
            or log["model_path"] != str(model)
            or log["completed_epochs"] != TRAIN["epochs"]
            or set(log["counts"]) != {"train", "val"}
            or min(log["counts"].values()) <= 0
        ):
            raise ValueError(f"incomplete training log for {name}")
        snapshots[name] = files
    if snapshots["base"]["val"]["sha256"] != snapshots["augmented"]["val"]["sha256"]:
        raise ValueError("validation examples changed between training runs")
    return fits, snapshots


def retrain(out=OUT, *, exclude=()):
    data = out / "data"
    out.mkdir(parents=True, exist_ok=False)
    data.mkdir()
    import torch

    torch.set_num_threads(2)
    write_once(out / "training_sources.json", sources())
    allowed = training_ids(ORIGINAL)
    raw = artifact(RAW)
    records = list(load_jsonl(RAW))
    ids = sorted(r["id"] for r in records)
    random.Random(7).shuffle(ids)
    if set(ids[:12000]) != allowed:
        raise ValueError("production split does not match seed 7")
    validation = data / "validation.jsonl"
    tests, _ = prior_boards()
    write_benchmark(
        validation, **VALIDATION, sources=sorted({*Path("data/raw").glob("*.jsonl"), *tests, *exclude})
    )
    preprocess_jsonl(validation, data / "val.jsonl")
    shutil.copyfile(ORIGINAL / "train.jsonl", data / "train.jsonl")
    base = fit(out, "base", raw)
    model = load_torch_predictor(verified(base["checkpoint"]), device_name="cpu")
    mined = data / "misses.jsonl"
    summary = write_failure_examples([r for r in records if r["id"] in allowed], model, mined)
    summary["augmentation"] = write_augmented_splits(data, mined, data / "augmented")
    write_once(out / "mining.json", summary)
    augmented = fit(out, "augmented", raw)
    write_once(out / "training_receipt.json", dict(base=base, augmented=augmented))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT, help="New directory for this run")
    parser.add_argument("--exclude", type=Path, action="append", default=[], help="Earlier test JSONL")
    args = parser.parse_args()
    retrain(args.run_dir, exclude=args.exclude)
