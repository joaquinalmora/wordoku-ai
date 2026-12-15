"""Compare FP32 TRMs on validation, freeze both choices, then claim one unseen test."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch

from wordoku_ai.benchmark import TEST_COUNT, environment
from wordoku_ai.data import load_jsonl, validate_dataset
from wordoku_ai.generate import fingerprints, generate
from wordoku_ai.retrain import artifact, digest, read, verified, write_once
from wordoku_ai.trm_data import (
    PRUNED,
    RUN,
    VALIDATION,
    VALIDATION_COUNT,
    encode,
    verify_data,
    version_keys,
)
from wordoku_ai.trm_model import Config, TRM, predict
from wordoku_ai.trm_train import EXPORT, check_pilot, load_ema, source_hashes

TEST = dict(seed=20261217, count=TEST_COUNT)
DEPTHS = (1, 2, 4, 8)
CACHE = PRUNED / "artifacts/comparison/sources/trm"
# jgalego/trm-sudoku-extreme 30156fa12589440ab3c89ac2de1472e49335a8aa
RELEASE = {
    "config.json": "0c9ce36f24a378c360a73cf96cfc8874ad86da600bad57a54b872f2bf5179c41",
    "model.safetensors": "78194e8e076bc6b59b0c78a4e35ec119cbff30a715c41193ca6796b2004720c4",
}


def released_model():
    """Read only the pinned, all-F32 checkpoint without executing repository code."""
    config, weights = [
        verified(dict(path=str(CACHE / name), sha256=sha))
        for name, sha in RELEASE.items()
    ]
    settings = read(config)
    del settings["num_heads"], settings["mlp_t"]
    model = TRM(Config(**settings))
    with weights.open("rb") as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        data = bytearray(stream.read())
    state = {}
    for name, spec in header.items():
        start, end = spec["data_offsets"]
        state[name] = torch.frombuffer(
            data, dtype=torch.float32, offset=start, count=(end - start) // 4
        ).reshape(spec["shape"])
    model.load_state_dict(state)
    return model.eval()


def score(model, records, depths):
    """Exact reference matches, with separate all-cell and blank-cell totals."""
    puzzles = torch.from_numpy(encode(records, "puzzle")).long()
    labels = torch.from_numpy(encode(records, "solution"))
    predictions = {d: [] for d in depths}
    for batch in puzzles.split(16):
        for depth, answers in predict(model, batch, depths).items():
            predictions[depth].append(answers)
    results = []
    blank = puzzles == 1
    for depth, batches in predictions.items():
        correct = torch.cat(batches) == labels
        solved = correct.all(-1)
        results.append(
            dict(
                depth=depth,
                solved=int(solved.sum()),
                count=len(records),
                correct_cells=int(correct.sum()),
                correct_blanks=int(correct[blank].sum()),
                blanks=int(blank.sum()),
                misses=[r["id"] for r, ok in zip(records, solved) if not ok],
            )
        )
    return results


def check_seed(paths, seed):
    for path in paths:
        for row in load_jsonl(path):
            previous = row.get("generation", {}).get("seed")
            if str(previous).lstrip("-") == str(abs(seed)):
                raise ValueError(f"seed already used in {path}")


def protocol_inputs(run):
    torch.set_num_threads(1)
    data = verify_data(run)
    check_seed([verified(ref) for ref in data["excluded"]], TEST["seed"])
    receipt = run / "training_receipt.json"
    training = read(receipt)
    bundle = read(run / "bundle.json")
    if (
        training["bundle"] != artifact(run / "bundle.json")
        or bundle["sources"] != source_hashes()
        or bundle["data"] != digest(run / "data.json")
    ):
        raise ValueError("training bundle changed")
    inputs = bundle["inputs"]
    budget = check_pilot(training["pilot"], inputs)
    checkpoints = [
        dict(step=i, file=artifact(run / f"artifacts/exports/ema-{i}.pt"))
        for i in range(EXPORT, budget + 1, EXPORT)
    ]
    exports = {Path(c["file"]["path"]).name: c["file"]["sha256"] for c in checkpoints}
    if training["checkpoints"] != checkpoints or training["results"] != dict(
        inputs=inputs, budget=budget, exports=exports
    ):
        raise ValueError("training receipt does not match exports")
    released = [artifact(CACHE / name) for name in RELEASE]
    if [ref["sha256"] for ref in released] != list(RELEASE.values()):
        raise ValueError("released checkpoint mismatch")
    return dict(
        inputs=inputs,
        training=artifact(receipt),
        data=artifact(run / "data.json"),
        checkpoints=checkpoints,
        released=released,
        validation=artifact(VALIDATION),
        environment=environment(),
        sources={
            name: digest(Path(__file__).with_name(name + ".py"))
            for name in ("trm_benchmark", "retrain", "benchmark")
        },
    )


def validate(run=RUN):
    path = run / "validation.json"
    if path.exists() or (run / "selection.json").exists():
        raise FileExistsError("validation already recorded")
    inputs = protocol_inputs(run)
    records = list(load_jsonl(verified(inputs["validation"])))
    if len(records) != VALIDATION_COUNT or validate_dataset(records):
        raise ValueError("invalid validation data")
    scratch = []
    for entry in inputs["checkpoints"]:
        step = entry["step"]
        model = load_ema(verified(entry["file"]), inputs["inputs"], step)
        scratch.extend(dict(step=step, **row) for row in score(model, records, DEPTHS))
        print(f"validated EMA at update {step}", flush=True)
    released = score(released_model(), records, (*DEPTHS, 16))
    if inputs != protocol_inputs(run):
        raise ValueError("inputs changed during validation")
    write_once(path, dict(protocol=inputs, scratch=scratch, released=released))
    write_once(run / "validation_receipt.json", artifact(path))


def checked_receipt(run, name):
    path = run / f"{name}.json"
    if read(run / f"{name}_receipt.json") != artifact(path):
        raise ValueError(f"{name} receipt mismatch")
    return read(path)


def decision(run):
    validation = checked_receipt(run, "validation")
    inputs = protocol_inputs(run)
    if inputs != validation["protocol"]:
        raise ValueError("validation inputs changed")
    scratch = max(
        validation["scratch"], key=lambda r: (r["solved"], -r["depth"], -r["step"])
    )
    released = max(validation["released"], key=lambda r: (r["solved"], -r["depth"]))
    checkpoint = next(c for c in inputs["checkpoints"] if c["step"] == scratch["step"])
    return dict(
        test=TEST,
        validation=artifact(run / "validation.json"),
        protocol=inputs,
        selection_order=[
            "most exact solves",
            "fewest steps of recursion",
            "earliest EMA",
        ],
        scratch=dict(**checkpoint, depth=scratch["depth"]),
        released=dict(depth=released["depth"]),
    )


def freeze(run=RUN):
    if (run / "data/benchmark.jsonl").exists() or (run / "test.claim").exists():
        raise FileExistsError("test already started")
    selection = decision(run)
    path = run / "selection.json"
    write_once(path, dict(created=datetime.now(timezone.utc).isoformat(), **selection))
    write_once(run / "selection_receipt.json", artifact(path))


def generate_test(run, selection):
    info = read(verified(selection["protocol"]["data"]))
    paths = [verified(ref) for ref in [*info["excluded"], info["originals"]]]
    excluded = {
        key for p in paths for row in load_jsonl(p) for key in fingerprints(row)
    }
    for ref in info["arrays"].values():
        excluded.update(version_keys(np.load(verified(ref), mmap_mode="r")))
    records = list(generate(**selection["test"], excluded=excluded))
    if len(records) != selection["test"]["count"] or validate_dataset(records):
        raise ValueError("invalid final cohort")
    with (run / "data/benchmark.jsonl").open("x") as stream:
        for row in records:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    return records


def final_test(run=RUN):
    claim = run / "test.claim"
    if (
        claim.exists()
        or (run / "test.json").exists()
        or (run / "data/benchmark.jsonl").exists()
    ):
        raise FileExistsError("test already started")
    selection = checked_receipt(run, "selection")
    if {k: v for k, v in selection.items() if k != "created"} != decision(run):
        raise ValueError("frozen selection changed")
    scratch = selection["scratch"]
    models = dict(
        scratch=load_ema(
            verified(scratch["file"]), selection["protocol"]["inputs"], scratch["step"]
        ),
        released=released_model(),
    )
    # Exclusive, durable claim precedes even generation. A crash consumes this attempt.
    write_once(
        claim, dict(selection=artifact(run / "selection.json"), test=selection["test"])
    )
    records = generate_test(run, selection)
    results = {}
    for name, model in models.items():
        start = time.perf_counter()
        row = score(model, records, [selection[name]["depth"]])[0]
        elapsed = time.perf_counter() - start
        results[name] = dict(
            **row, elapsed_seconds=elapsed, mean_ms=1000 * elapsed / len(records)
        )
    path = run / "test.json"
    write_once(
        path,
        dict(
            claim=artifact(claim),
            data=artifact(run / "data/benchmark.jsonl"),
            results=results,
        ),
    )
    write_once(
        run / "receipt.json",
        dict(test=artifact(path), selection=artifact(run / "selection.json")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"validate": validate, "freeze": freeze, "final-test": final_test}
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args().command]()
