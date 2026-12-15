"""Select on validation, freeze, then generate and evaluate an unseen suite once."""

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from wordoku_ai.data import load_jsonl, validate_dataset
from wordoku_ai.generate import write_benchmark, fingerprints
from wordoku_ai.retrain import (
    OUT,
    TRAIN,
    VALIDATION,
    artifact,
    digest,
    prior_boards,
    read,
    sources,
    verified,
    write_once,
    verify_fits,
)
from wordoku_ai.solve_eval import load_torch_predictor, write_solve_report

MANIFEST = OUT / "manifest.json"
EXTERNAL_HISTORY = Path("data/processed/benchmark_history")
SETTINGS = dict(cell_selector="mrv", score_mode="log_prob", prune_contradictions=True, max_steps=81)
BEAMS = {
    "beam2": dict(strategy="beam", beam_width=2, max_nodes=150),
    "beam8-cap75": dict(strategy="beam", beam_width=8, max_nodes=75),
    "beam8-cap150": dict(strategy="beam", beam_width=8, max_nodes=150),
    "beam8": dict(strategy="beam", beam_width=8, max_nodes=500),
    "beam32": dict(strategy="beam", beam_width=32, max_nodes=8000),
    "adaptive": dict(
        strategy="adaptive_beam",
        adaptive_attempts=[[32, 8000, None], [64, 16000, None], [128, 32000, None]],
    ),
}
DFS = {
    f"dfs{cap}": dict(strategy="backtrack", max_nodes=cap) for cap in (75, 150, 500, 8000, 56000)
}
TEST_COUNT = 1500
# Also block the TRM training seed and its reserved one-shot final seed.
CONSUMED_TEST_SEEDS = {20261215, 20261216, 20261217, 20261218}


def environment():
    import torch
    import numpy

    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=numpy.__version__,
        platform=platform.platform(),
        machine=platform.machine(),
        device="cpu",
        threads=1,
    )


def plan(models):
    return [
        dict(name=f"{policy}-{name}", policy=policy, settings={**SETTINGS, **settings})
        for name, settings in (BEAMS | DFS).items()
        for policy in (["uniform"] if name in DFS else ["uniform", "lcv", *models])
    ]


def evaluate_suite(records, configs, checkpoints, *, details_dir=None):
    import torch

    torch.set_num_threads(1)
    models = {
        key: load_torch_predictor(verified(ref), device_name="cpu")
        for key, ref in checkpoints.items()
    }
    if details_dir is not None:
        details_dir.mkdir(parents=True, exist_ok=False)
    results = {}
    with TemporaryDirectory() as work:
        for spec in configs:
            name, policy = spec["name"], spec["policy"]
            report = write_solve_report(
                records,
                models.get(policy, policy),
                Path(work) / "detail.json",
                progress=False,
                **spec["settings"],
            )
            detail = report["records"]
            if details_dir is not None:
                path = details_dir / f"{name}.jsonl.gz"
                with gzip.open(path, "xt", encoding="utf-8", compresslevel=6) as stream:
                    for row in detail:
                        stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                report["records_file"] = artifact(path)
                del report["records"]
            del report["report_path"], report["model_path"]
            report["policy"] = policy
            report["misses"] = [row["id"] for row in detail if not row["solved"]]
            if report["strategy"] == "adaptive_beam":
                report["attempt_counts"] = [
                    sum(len(r["adaptive_attempts"]) == i for r in detail)
                    for i in range(1, len(report["adaptive_attempts"]) + 1)
                ]
            results[name] = report
            print(name, report["solved_count"], len(records), flush=True, file=sys.stderr)
    return results


def validate(out=OUT):
    path = out / "validation.json"
    if path.exists() or (out / "manifest.json").exists():
        raise FileExistsError("validation already recorded")
    if read(out / "training_sources.json") != sources():
        raise ValueError("training source changed before validation")
    fits, snapshots = verify_fits(out)
    training_receipt = artifact(out / "training_receipt.json")
    data = snapshots["base"]["validation"]
    records = list(load_jsonl(verified(data)))
    if len(records) != VALIDATION["count"] or validate_dataset(records):
        raise ValueError("invalid validation data")
    checkpoints = {k: fit["checkpoint"] for k, fit in fits.items()}
    configs = plan(checkpoints)
    results = evaluate_suite(records, configs, checkpoints, details_dir=out / "records/validation")
    # Lexicographic, stable ties favour the simpler unaugmented fit.
    ordering = ["adaptive", "beam32", "beam8", "beam2"]
    selected = max(
        checkpoints,
        key=lambda k: tuple(results[f"{k}-{name}"]["solved_count"] for name in ordering),
    )
    write_once(
        path,
        dict(
            data=data,
            checkpoints=checkpoints,
            training_receipt=training_receipt,
            configs=configs,
            results=results,
            selection_order=ordering,
            selected=selected,
            sources=sources(),
            environment=environment(),
        ),
    )
    write_once(out / "validation_receipt.json", artifact(path))


def check_disjoint(records, paths):
    seen = {key for path in paths for r in load_jsonl(path) for key in fingerprints(r)}
    for record in records:
        keys = fingerprints(record)
        if seen.intersection(keys):
            raise ValueError(f"overlap with existing puzzle: {record['id']}")
        seen.update(keys)


def freeze(out=OUT, *, exclude=(), test_seed=None):
    if test_seed is None:
        raise ValueError("freeze requires --test-seed")
    if abs(test_seed) in CONSUMED_TEST_SEEDS:
        raise ValueError(f"test seed {test_seed} has already been consumed")
    data = out / "data"
    validation_ref = artifact(out / "validation.json")
    receipt = out / "validation_receipt.json"
    if not receipt.is_file() or read(receipt) != validation_ref:
        raise ValueError("validation result does not match this run's receipt")
    validation = read(out / "validation.json")
    if validation["sources"] != sources() or validation["environment"] != environment():
        raise ValueError("validation code or runtime changed")
    training_sources = read(out / "training_sources.json")
    if training_sources != validation["sources"]:
        raise ValueError("training and validation source mismatch")
    if validation["training_receipt"] != artifact(out / "training_receipt.json"):
        raise ValueError("validation does not match this run's training receipt")
    fits, snapshots = verify_fits(out)
    tests, validations = prior_boards()
    # Reuse validation for paired comparisons, but never reuse a consumed test.
    sources_to_exclude = tests.union(Path("data/raw").glob("*.jsonl"))
    val = verified(validation["data"])
    check_disjoint(load_jsonl(val), sources_to_exclude)
    prior = sorted(
        p for p in sources_to_exclude.union(validations, exclude) if p.resolve() != val.resolve()
    )
    for row in validation["results"].values():
        verified(row["records_file"])
    selected = validation["selected"]
    model = verified(validation["checkpoints"][selected])
    demo = out / "demo.jsonl"
    with demo.open("x") as stream:
        stream.writelines(val.read_text().splitlines(keepends=True)[:8])
    test_spec = dict(seed=test_seed, count=TEST_COUNT)
    decision = dict(
        created=datetime.now(timezone.utc).isoformat(),
        selected=selected,
        checkpoint=artifact(model),
        configs=plan(["mlp"]),
        test=test_spec,
        excluded=[artifact(p) for p in prior],
        temperature=1.0,
        validation=validation_ref,
        sources=sources(),
        environment=environment(),
    )
    write_once(out / "selection.json", decision)
    test = data / "benchmark.jsonl"
    write_benchmark(test, **test_spec, sources=[*prior, val])
    check_disjoint(load_jsonl(test), [*prior, val])
    if not out.resolve().is_relative_to(Path.cwd()):
        # External runs may move or disappear. Keep only the generated boards
        # in the ignored local history so subsequent runs can still exclude them.
        for path in (val, test):
            archive = EXTERNAL_HISTORY / digest(path) / "data" / path.name
            archive.parent.mkdir(parents=True, exist_ok=True)
            if not archive.exists():
                shutil.copyfile(path, archive)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = dict(
        **decision,
        base_revision=revision,
        uncommitted=True,
        split_seed=7,
        training=TRAIN,
        training_threads=2,
        validation_generation=VALIDATION,
        validation_data=artifact(val),
        test_data=artifact(test),
        demo=artifact(demo),
        selection=artifact(out / "selection.json"),
        training_sources=training_sources,
        training_receipt=validation["training_receipt"],
        training_inputs=[
            snapshots["base"]["train"],
            snapshots["base"]["val"],
            snapshots["augmented"]["misses"],
            snapshots["augmented"]["train"],
            snapshots["augmented"]["val"],
        ],
        logs=dict(
            base=fits["base"]["log"],
            augmented=fits["augmented"]["log"],
            mining=snapshots["augmented"]["mining"],
        ),
    )
    write_once(out / "manifest.json", manifest)


def load_manifest(path=MANIFEST):
    manifest = read(path)
    receipt = Path(path).with_name("receipt.json")
    if receipt.exists() and read(receipt)["manifest"]["sha256"] != digest(path):
        raise ValueError("manifest hash mismatch")
    decision = read(verified(manifest["selection"]))
    if any(manifest[k] != v for k, v in decision.items()):
        raise ValueError("manifest conflicts with frozen selection")
    manifest["checkpoint_provenance"] = (
        "input_hash_recorded" if "training_receipt" in manifest else "legacy_unhashed"
    )
    return manifest


def check_replay_sources(manifest):
    """Reading sealed logs is safe across revisions. Executing a policy needs the original engine."""
    if manifest["checkpoint_provenance"] == "legacy_unhashed":
        print("Warning: Legacy checkpoints have no embedded training input hash.", file=sys.stderr)
    recorded = manifest["sources"]
    current = sources()
    changed = sorted(
        k for k in recorded.keys() | current.keys() if recorded.get(k) != current.get(k)
    )
    if {"search", "solve_eval"}.intersection(changed):
        raise ValueError(
            "Cannot replay this run. Search source hashes differ for "
            + ", ".join(k for k in changed if k in {"search", "solve_eval"})
        )
    if changed:
        message = "Search matches the recorded run. Other source hashes differ for " + ", ".join(
            changed
        )
        print(f"Warning: {message}", file=sys.stderr)
        return message
    return None


def final_test(out=OUT):
    final = out / "test.json"
    manifest = out / "manifest.json"
    if final.exists():
        raise FileExistsError("final test already started")
    m = load_manifest(manifest)
    if m["sources"] != sources() or m["environment"] != environment():
        raise ValueError("frozen source or runtime changed")
    records = list(load_jsonl(verified(m["test_data"])))
    if len(records) != m["test"]["count"] or validate_dataset(records):
        raise ValueError("invalid final benchmark")
    check_disjoint(records, [verified(ref) for ref in [*m["excluded"], m["validation_data"]]])
    verified(m["checkpoint"])
    # Claim the result path before any scoring. A crash cannot trigger an implicit retry.
    with final.open("x") as stream:
        results = evaluate_suite(
            records, m["configs"], {"mlp": m["checkpoint"]}, details_dir=out / "records/test"
        )
        json.dump(
            dict(manifest=artifact(manifest), results=results), stream, indent=2, allow_nan=False
        )
        stream.write("\n")
    write_once(out / "receipt.json", dict(test=artifact(final), manifest=artifact(manifest)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"validate": validate, "freeze": freeze, "final-test": final_test}
    parser.add_argument("phase", choices=commands)
    parser.add_argument("--run-dir", type=Path, default=OUT)
    parser.add_argument("--test-seed", type=int, help="Unused test seed, required for freeze")
    parser.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="Keep puzzles in this JSONL file out of the new test set. Validation may overlap.",
    )
    args = parser.parse_args(argv)
    if args.phase == "freeze":
        try:
            freeze(args.run_dir, exclude=args.exclude, test_seed=args.test_seed)
        except ValueError as error:
            parser.error(str(error))
    elif args.test_seed is not None or args.exclude:
        parser.error("--test-seed and --exclude are only for freeze")
    else:
        commands[args.phase](args.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
