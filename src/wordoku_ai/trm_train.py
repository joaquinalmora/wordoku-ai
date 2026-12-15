"""Local smoke and packaging, standalone GPU trainer, and verified EMA import.

Training recipe adapted from jgalego/trm-sudoku-extreme (MIT, see trm_model).
The GPU bundle needs only this module, trm_model, Torch, NumPy and the arrays.
Exit 75 means the deadline or SIGTERM interrupted the run. Restart with a new deadline.
"""

import argparse
from contextlib import contextmanager
import copy
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from wordoku_ai.trm_model import (
    Config,
    TRM,
    adam_atan2,
    new_carry,
    predict,
    restart,
    sign_sgd,
    supervise,
    update_ema,
)

BATCH = 256
SAVE = 1000
EXPORT = 5000
RESERVE = 120
PILOT_WARMUP = 10
MEASURE = 100
SEED = 20261218
SHAPE = (12000, 32, 81)
ARRAYS = ("inputs.npy", "labels.npy")
SOURCES = ("wordoku_ai/trm_model.py", "wordoku_ai/trm_train.py")
FILES = (
    *ARRAYS,
    *SOURCES,
    "wordoku_ai/__init__.py",
    "requirements.txt",
    "run_gpu.sh",
    "config.json",
)
PINS = "numpy==2.5.5\ntorch==2.15.0\n"
LAUNCH = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
python -m wordoku_ai.trm_train verify-inputs
exec python -m wordoku_ai.trm_train train "$@"
"""


def recipe():
    return dict(
        model=asdict(Config()),
        seed=SEED,
        batch_size=BATCH,
        lr=1e-4,
        weight_decay=1.0,
        warmup=2000,
        ema=0.999,
        halt_exploration=0.1,
        checkpoint_every=SAVE,
        export_every=EXPORT,
        shape=list(SHAPE),
        pilot_warmup=PILOT_WARMUP,
        pilot_updates=MEASURE,
        reserve_seconds=RESERVE,
        budget_fraction=0.90,
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".pt":
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load(path, device="cpu"):
    return torch.load(path, weights_only=True, map_location=device)


def verify_exports(folder, step, exports):
    expected = {f"ema-{i}.pt" for i in range(EXPORT, step + 1, EXPORT)}
    if exports.keys() != expected:
        raise ValueError("checkpoint export checksums do not match completed updates")
    for path in folder.glob("ema-*.pt"):
        if path.name not in expected:
            raise ValueError(f"EMA export has no matching checkpoint: {path.name}")
    for name, sha in exports.items():
        if digest(folder / name) != sha:
            raise ValueError(f"EMA export checksum mismatch: {name}")


def require_finite(tensors, name, step):
    # Reduce on device so the check synchronizes once per group, not per tensor.
    if not torch.stack([torch.isfinite(t).all() for t in tensors]).all():
        raise FloatingPointError(f"non-finite {name} at update {step}")


class Trainer:
    def __init__(self, arrays, device, *, batch, warmup):
        torch.manual_seed(SEED)
        self.rng = np.random.default_rng(SEED)
        self.order = np.empty(0, dtype=np.int64)
        self.arrays = arrays
        self.device = device
        self.warmup = warmup
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = TRM(Config(), dtype).to(device)
        self.ema = copy.deepcopy(self.model).requires_grad_(False)
        self.adam = adam_atan2(
            p for name, p in self.model.named_parameters() if name != "puzzle_emb"
        )
        self.carry = new_carry(self.model, batch)
        self.exports = {}

    @property
    def step(self):
        return self.adam.state["count"]

    def update(self):
        # Consume one version per new row. Unfinished rows retain their puzzle.
        fresh = self.carry["halted"]
        count = int(fresh.sum())
        if count:
            n, versions = self.arrays[0].shape[:2]
            while len(self.order) < count:
                self.order = np.concatenate([self.order, self.rng.permutation(n)])
            idx, self.order = self.order[:count], self.order[count:]
            version = self.rng.integers(versions, size=count)
            for field, array in zip(("puzzles", "solutions"), self.arrays):
                self.carry[field][fresh] = torch.as_tensor(
                    array[idx, version], device=self.device, dtype=torch.long
                )
        self.carry = restart(self.model, self.carry)
        loss = supervise(self.model, self.carry)
        # Both optimizers clear gradients, and sign SGD can mask infinity.
        require_finite(
            (p.grad for p in self.model.parameters()), "gradient", self.step + 1
        )
        lr = 1e-4 * min(1.0, (self.step + 1) / self.warmup)
        self.adam(lr)
        sign_sgd(self.model.puzzle_emb, lr, 1.0)
        update_ema(self.ema, self.model, 0.999)
        require_finite(self.ema.state_dict().values(), "EMA", self.step)
        return loss

    def state(self):
        return dict(
            model=self.model.state_dict(),
            ema=self.ema.state_dict(),
            adam=self.adam.state,
            carry=self.carry,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if self.device == "cuda" else None,
            sampler=self.rng.bit_generator.state,
            order=torch.from_numpy(self.order.copy()),
        )

    def save(self, path, inputs, budget):
        atomic(
            path,
            dict(**self.state(), inputs=inputs, budget=budget, exports=self.exports),
        )

    def resume(self, path, inputs):
        state = load(path, self.device)
        if state["inputs"] != inputs:
            raise ValueError("checkpoint input mismatch")
        # Older checkpoints have no checksums and are safe only before the first export.
        exports = state.get("exports", {})
        verify_exports(path.parent, state["adam"]["count"], exports)
        self.exports = exports
        self.model.load_state_dict(state["model"])
        self.ema.load_state_dict(state["ema"])
        self.adam.state.update(state["adam"])
        self.carry = state["carry"]
        self.rng.bit_generator.state = state["sampler"]
        self.order = state["order"].cpu().numpy()
        torch.set_rng_state(state["rng"].cpu())
        if self.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        return state["budget"]

    def export(self, path, inputs):
        atomic(path, dict(inputs=inputs, step=self.step, ema=self.ema.state_dict()))


def load_ema(path, inputs, step):
    state = load(path)
    if state["inputs"] != inputs or state["step"] != step:
        raise ValueError("wrong EMA input or update")
    model = TRM(Config())
    model.load_state_dict(state["ema"])
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("nonfinite EMA")
    return model.eval()


def load_arrays(folder):
    arrays = [np.load(folder / name, allow_pickle=False) for name in ARRAYS]
    for array in arrays:
        if array.shape != SHAPE or array.dtype != np.uint8 or array.max() > 10:
            raise ValueError("invalid training array")
    x, y = arrays
    if x.min() < 1 or y.min() < 2 or ((x != 1) & (x != y)).any():
        raise ValueError("invalid training tokens or givens")
    return arrays


def smoke(run):
    from wordoku_ai.trm_data import verify_data

    verify_data(run)
    torch.set_num_threads(2)
    folder = run / "artifacts/smoke"
    folder.mkdir(parents=True, exist_ok=True)
    inputs = digest(run / "data.json")
    data = [a[:16, :1] for a in load_arrays(run / "data")]
    trainer = Trainer(data, "cpu", batch=8, warmup=8)
    for _ in range(8):
        trainer.update()
    start = time.perf_counter()
    losses = [trainer.update().item() for _ in range(MEASURE)]
    elapsed = time.perf_counter() - start
    first, last = np.mean(losses[:16]), np.mean(losses[-16:])
    if not np.isfinite(losses).all():
        raise ValueError("nonfinite smoke loss")
    path = folder / "state.pt"
    trainer.save(path, inputs, trainer.step + 6)
    expected = [trainer.update().item() for _ in range(6)]
    state = trainer.state()
    resumed = Trainer(data, "cpu", batch=8, warmup=8)
    resumed.resume(path, inputs)
    actual = [resumed.update().item() for _ in range(6)]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    restored = resumed.state()
    if restored.pop("sampler") != state.pop("sampler"):
        raise ValueError("sampler state changed on resume")
    torch.testing.assert_close(restored, state, rtol=0, atol=0)
    # Time only the 100 updates above. Separately demonstrate memorization
    # from fresh initial states, including blanks on all sixteen originals.
    puzzles = torch.from_numpy(data[0][:, 0]).long()
    labels = torch.from_numpy(data[1][:, 0])
    for target in range(150, 1801, 50):
        recent = [resumed.update().item() for _ in range(target - resumed.step)]
        answers = predict(resumed.model, puzzles, [8])[8]
        solved = int((answers == labels).all(-1).sum())
        if solved == len(labels):
            break
    final_loss = np.mean(recent[-16:])
    if solved != len(labels) or not final_loss < first:
        raise ValueError(
            f"overfit failed at {resumed.step}: {solved}/16, loss {final_loss}"
        )
    export = folder / "ema.pt"
    resumed.export(export, inputs)
    model = load_ema(export, inputs, resumed.step)
    predictions = predict(model, puzzles, [8])[8]
    result = dict(
        device="cpu",
        threads=torch.get_num_threads(),
        batch=8,
        originals=16,
        parameters=sum(p.numel() for p in model.parameters()),
        warmup=8,
        measured_updates=MEASURE,
        elapsed_seconds=elapsed,
        updates_per_second=MEASURE / elapsed,
        rows_per_second=8 * MEASURE / elapsed,
        first_16_loss=first,
        last_16_loss=last,
        overfit_updates=resumed.step,
        overfit_loss=final_loss,
        overfit_solved=solved,
        ema_solved=int((predictions == labels).all(-1).sum()),
        resume_exact=True,
        resume_updates=6,
        ema_sha256=digest(export),
        inference=str(model.dtype),
        inference_shape=list(predictions.shape),
        inputs=inputs,
        sources=source_hashes(),
    )
    atomic(run / "smoke.json", result)
    print(json.dumps(result, indent=2))


def update_budget(rate, seconds_left):
    return int(max(0, seconds_left - RESERVE) * rate * 0.90 // EXPORT) * EXPORT


def source_hashes():
    return {name: digest(Path(__file__).with_name(Path(name).name)) for name in SOURCES}


@contextmanager
def stop_on_term(expired):
    terminated = False

    def stop(signum, frame):
        nonlocal terminated
        terminated = True

    def reason():
        if terminated:
            return "SIGTERM"
        if expired():
            return "deadline"

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield reason
    finally:
        signal.signal(signal.SIGTERM, previous)


def interrupted(reason, message):
    print(f"Interrupted by {reason}. {message}", file=sys.stderr, flush=True)
    raise SystemExit(75)


def fit(folder, arrays, device, inputs, budget, expired):
    checkpoint = folder / "state.pt"
    resume = checkpoint.is_file()
    if not resume:
        verify_exports(folder, 0, {})
    with stop_on_term(expired) as stopping:
        trainer = Trainer(arrays, device, batch=BATCH, warmup=recipe()["warmup"])
        if resume and trainer.resume(checkpoint, inputs) != budget:
            raise ValueError("pilot budget changed on resume")
        while trainer.step < budget:
            if reason := stopping():
                trainer.save(checkpoint, inputs, budget)
                interrupted(
                    reason, f"Resume from update {trainer.step} in {checkpoint}."
                )
            loss = trainer.update()
            step = trainer.step
            if step % 100 == 0:
                print(f"update {step}/{budget} loss {loss.item():.6f}", flush=True)
            if step % EXPORT == 0:
                path = folder / f"ema-{step}.pt"
                trainer.export(path, inputs)
                trainer.exports[path.name] = digest(path)
            if step % SAVE == 0 or step == budget:
                trainer.save(checkpoint, inputs, budget)
        verify_exports(folder, budget, trainer.exports)
        atomic(
            folder / "results.json",
            dict(inputs=inputs, budget=budget, exports=trainer.exports),
        )


def pilot(folder, arrays, inputs, remaining):
    # Discard pilot weights. Production starts from the same seed on every machine.
    with stop_on_term(lambda: remaining() <= RESERVE) as stopping:
        trainer = Trainer(arrays, "cuda", batch=BATCH, warmup=recipe()["warmup"])
        for i in range(PILOT_WARMUP + MEASURE):
            if reason := stopping():
                trainer.save(folder / "pilot-interrupted.pt", inputs, 0)
                interrupted(reason, "Rerun the pilot before starting training.")
            if i == PILOT_WARMUP:
                torch.cuda.synchronize()
                start = time.perf_counter()
            trainer.update()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        rate = MEASURE / elapsed
        left = remaining()
        budget = update_budget(rate, left)
        result = dict(
            inputs=inputs,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            seconds=elapsed,
            updates_per_second=rate,
            remaining_seconds=left,
            budget=budget,
        )
        print(json.dumps(result), flush=True)
        if reason := stopping():
            interrupted(reason, "Rerun the pilot before starting training.")
        if not budget:
            raise SystemExit("insufficient time for an export")
        atomic(folder / "pilot.json", result)
        return result


def check_pilot(report, inputs):
    for field in ("seconds", "updates_per_second", "remaining_seconds"):
        value = report[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"pilot {field} must be positive and finite")
    if type(report["budget"]) is not int or report["budget"] < EXPORT:
        raise ValueError("pilot budget must cover at least one EMA export")
    budget = update_budget(report["updates_per_second"], report["remaining_seconds"])
    if (
        report["inputs"] != inputs
        or report["budget"] != budget
        or report["updates_per_second"] != MEASURE / report["seconds"]
    ):
        raise ValueError("pilot inputs or budget mismatch")
    return budget


def train(folder, deadline):
    if deadline.utcoffset() != timedelta(0):
        raise ValueError("--deadline-utc must include Z or +00:00")

    def remaining():
        return (deadline - datetime.now(timezone.utc)).total_seconds()

    arrays, inputs = verify_inputs(folder)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("training requires a BF16 CUDA device")
    if remaining() <= RESERVE:
        interrupted("deadline", "No training time remains. Supply a later deadline.")
    out = folder / "results"
    out.mkdir(exist_ok=True)
    if (out / "results.json").exists():
        raise FileExistsError("training already complete")
    path = out / "pilot.json"
    if path.exists():
        report = read(path)
    else:
        # A fresh pilot cannot establish the provenance of earlier exports.
        verify_exports(out, 0, {})
        report = pilot(out, arrays, inputs, remaining)
    budget = check_pilot(report, inputs)
    fit(out, arrays, "cuda", inputs, budget, lambda: remaining() <= RESERVE)


def checksums(folder):
    return "".join(f"{digest(folder / name)}  {name}\n" for name in FILES)


def verify_inputs(folder):
    manifest = folder / "SHA256SUMS"
    if manifest.read_text() != checksums(folder):
        raise ValueError("bundle checksum mismatch")
    config = read(folder / "config.json")
    if (
        config["recipe"] != recipe()
        or (folder / "requirements.txt").read_text() != PINS
    ):
        raise ValueError("unexpected training recipe")
    if any(digest(folder / name) != sha for name, sha in source_hashes().items()):
        raise ValueError("running code differs from bundle")
    if f"numpy=={np.__version__}\ntorch=={torch.__version__.split('+')[0]}\n" != PINS:
        raise ValueError("install the pinned requirements before training")
    return load_arrays(folder), digest(manifest)


def package(run):
    from wordoku_ai.trm_data import verify_data

    if (run / "training_receipt.json").exists():
        raise FileExistsError("results already imported")
    verify_data(run)
    folder = run / "artifacts"
    folder.mkdir(exist_ok=True)
    archive = folder / "gpu.tar.gz"
    with TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        (root / "wordoku_ai").mkdir()
        (root / "wordoku_ai/__init__.py").touch()
        for name in SOURCES:
            shutil.copyfile(Path(__file__).with_name(Path(name).name), root / name)
        for name in ARRAYS:
            shutil.copyfile(run / "data" / name, root / name)
        (root / "run_gpu.sh").write_text(LAUNCH)
        (root / "run_gpu.sh").chmod(0o755)
        (root / "requirements.txt").write_text(PINS)
        data = digest(run / "data.json")
        atomic(root / "config.json", dict(data=data, recipe=recipe()))
        (root / "SHA256SUMS").write_text(checksums(root))
        _, inputs = verify_inputs(root)
        # Explicit entries keep workstation metadata and unrelated files out.
        with gzip.GzipFile(
            root / archive.name, "wb", compresslevel=6, mtime=0
        ) as zipped:
            with tarfile.open(fileobj=zipped, mode="w") as tar:
                for name in (*FILES, "SHA256SUMS"):
                    info = tarfile.TarInfo(name)
                    info.size = (root / name).stat().st_size
                    info.mode = 0o755 if name == "run_gpu.sh" else 0o644
                    with (root / name).open("rb") as stream:
                        tar.addfile(info, stream)
        (root / archive.name).replace(archive)
    sha = digest(archive)
    archive.with_suffix(".gz.sha256").write_text(f"{sha}  {archive.name}\n")
    atomic(
        run / "bundle.json",
        dict(
            inputs=inputs,
            data=data,
            sources=source_hashes(),
            sha256=sha,
            bytes=archive.stat().st_size,
        ),
    )
    print(archive, archive.stat().st_size, sha)
    return archive


def import_results(run, folder):
    from wordoku_ai.retrain import artifact, write_once
    from wordoku_ai.trm_data import verify_data

    verify_data(run)
    bundle = read(run / "bundle.json")
    if (
        bundle["data"] != digest(run / "data.json")
        or bundle["sources"] != source_hashes()
    ):
        raise ValueError("packaged data or code changed")
    inputs = bundle["inputs"]
    pilot_report = read(folder / "pilot.json")
    budget = check_pilot(pilot_report, inputs)
    results = read(folder / "results.json")
    names = {f"ema-{i}.pt": i for i in range(EXPORT, budget + 1, EXPORT)}
    if (
        results["inputs"] != inputs
        or results["budget"] != budget
        or results["exports"].keys() != names.keys()
    ):
        raise ValueError("incomplete or mismatched results")
    target = run / "artifacts/exports"
    if target.exists() or (run / "training_receipt.json").exists():
        raise FileExistsError("results already imported")
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "exports"
        stage.mkdir()
        for name, step in names.items():
            shutil.copyfile(folder / name, stage / name)
            if digest(stage / name) != results["exports"][name]:
                raise ValueError("EMA checksum mismatch")
            load_ema(stage / name, inputs, step)
        stage.rename(target)
    write_once(
        run / "training_receipt.json",
        dict(
            bundle=artifact(run / "bundle.json"),
            pilot=pilot_report,
            results=results,
            checkpoints=[
                dict(step=i, file=artifact(target / name)) for name, i in names.items()
            ],
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("package", "smoke", "verify-inputs"):
        commands.add_parser(name)
    commands.add_parser("train").add_argument(
        "--deadline-utc", type=datetime.fromisoformat, required=True
    )
    commands.add_parser("import-results").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "train":
        try:
            train(Path.cwd(), args.deadline_utc)
        except FloatingPointError as error:
            raise SystemExit(f"Training stopped: {error}") from error
    elif args.command == "verify-inputs":
        _, inputs = verify_inputs(Path.cwd())
        print(f"verified {inputs}")
    else:
        from wordoku_ai.trm_data import RUN

        if args.command == "import-results":
            import_results(RUN, args.folder)
        else:
            {"package": package, "smoke": smoke}[args.command](RUN)


if __name__ == "__main__":
    main()
