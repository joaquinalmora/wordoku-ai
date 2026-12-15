"""Prepare Wordoku originals and paired Sudoku symmetries for TRM."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from wordoku_ai.benchmark import check_disjoint
from wordoku_ai.data import load_jsonl, validate_dataset
from wordoku_ai.generate import fingerprints, write_benchmark
from wordoku_ai.retrain import (
    artifact,
    digest,
    prior_boards,
    read,
    verified,
    write_once,
)

RUN = Path("experiments/trm_wordoku_01")
PRUNED = Path("experiments/pruned")
VALIDATION = PRUNED / "data/validation.jsonl"
VALIDATION_COUNT = 500
TRAIN_SEED = 20261218
COUNT = 12000
VERSIONS = 32


def history(run=RUN):
    tests, validations = prior_boards()
    # prior_boards returns checkout-relative paths even for an absolute run.
    own_test = (run / "data/benchmark.jsonl").resolve()
    return sorted(
        {path for path in tests if path.resolve() != own_test}
        | validations
        | set(Path("data/raw").glob("*.jsonl"))
        | {VALIDATION, PRUNED / "data/benchmark.jsonl"}
    )


def frozen_history(run=RUN):
    for previous in (Path("experiments/clean"), PRUNED):
        manifest = read(verified(read(previous / "receipt.json")["manifest"]))
        for ref in [
            manifest["validation_data"],
            manifest["test_data"],
            *manifest["excluded"],
        ]:
            verified(ref)
    if len(list(load_jsonl(VALIDATION))) != VALIDATION_COUNT:
        raise ValueError("wrong validation size")
    return [artifact(path) for path in history(run)]


def encode(records, field):
    """Blank = 1, Wordoku values 0..8 = tokens 2..10."""
    return np.array(
        [[1 if v is None else v + 2 for v in row[field]["cells"]] for row in records],
        dtype=np.uint8,
    )


def arrays(records, seed):
    """Adapted from jgalego/trm-sudoku-extreme trm.py (MIT, see trm_model)."""
    rng = np.random.default_rng(seed)
    puzzles, labels = (
        np.repeat(encode(records, k)[:, None], VERSIONS, axis=1)
        for k in ("puzzle", "solution")
    )

    def axis():
        return np.concatenate(
            [3 * group + rng.permutation(3) for group in rng.permutation(3)]
        )

    for puzzle, solution in zip(puzzles, labels):
        pair = np.stack((puzzle[0], solution[0])).reshape(2, 9, 9)
        for j in range(1, VERSIONS):
            digits = np.concatenate([[0, 1], rng.permutation(9) + 2]).astype(np.uint8)
            rows, cols = axis(), axis()
            grid = pair.transpose(0, 2, 1) if rng.random() < 0.5 else pair
            puzzle[j], solution[j] = digits[grid[:, rows][:, :, cols]].reshape(2, 81)
    return puzzles, labels


def version_keys(array):
    """Same canonical bytes as generate.canonical, including letter renamings."""
    for row in array.reshape(-1, 81):
        tokens = row.tobytes()
        order = dict.fromkeys(tokens)
        order.pop(1, None)
        yield tokens.translate(
            bytes.maketrans(bytes([1, *order]), bytes([9, *range(len(order))]))
        )


def prepare(run=RUN):
    refs = frozen_history(run)
    paths = [verified(ref) for ref in refs]
    data = run / "data"
    data.mkdir(parents=True, exist_ok=False)
    original = data / "originals.jsonl"
    write_benchmark(original, seed=TRAIN_SEED, count=COUNT, sources=paths)
    records = list(load_jsonl(original))
    targets = Counter(r["generation"]["target"] for r in records)
    if targets != {target: COUNT // 3 for target in (32, 27, 23)} or validate_dataset(
        records
    ):
        raise ValueError("invalid training cohort")
    check_disjoint(records, paths)
    excluded = {k for p in paths for r in load_jsonl(p) for k in fingerprints(r)}
    files = {}
    for name, array in zip(("inputs.npy", "labels.npy"), arrays(records, TRAIN_SEED)):
        if not excluded.isdisjoint(version_keys(array)):
            raise ValueError("augmentation overlaps history")
        np.save(data / name, array)
        files[name] = artifact(data / name)
    if refs != frozen_history(run):
        raise ValueError("history changed during generation")
    write_once(
        run / "data.json",
        dict(
            seed=TRAIN_SEED,
            targets=targets,
            versions=VERSIONS,
            excluded=refs,
            originals=artifact(original),
            arrays=files,
            code={
                name: digest(Path(__file__).with_name(name + ".py"))
                for name in ("trm_data", "generate", "search", "data")
            },
        ),
    )
    write_once(run / "data_receipt.json", artifact(run / "data.json"))
    print(files)


def verify_data(run):
    if read(run / "data_receipt.json") != artifact(run / "data.json"):
        raise ValueError("data receipt mismatch")
    info = read(run / "data.json")
    if info["excluded"] != frozen_history(run):
        raise ValueError("training exclusions changed")
    for name, sha in info["code"].items():
        if digest(Path(__file__).with_name(name + ".py")) != sha:
            raise ValueError("data source changed")
    verified(info["originals"])
    for ref in info["arrays"].values():
        verified(ref)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.parse_args()
    prepare()
