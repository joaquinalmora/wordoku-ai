"""Local web lab for lightweight Wordoku model experiments."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import random
import secrets
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse
import uuid

from wordoku_ai.benchmark import MANIFEST, check_replay_sources, load_manifest, read, verified
from wordoku_ai.champion import demo_configs, frozen_result
from wordoku_ai.data import load_jsonl
from wordoku_ai.simulator import trace_record


JSON = dict[str, Any]
Runner = Callable[[list[JSON], str, "JobManager"], None]


class BusyError(RuntimeError):
    """Raised when the lab is already running a long job."""


def discover_model_registry(runs_dir: str | Path, experiments_dir: str | Path) -> list[JSON]:
    """Discover training runs, champion configs, and local torch checkpoints."""
    runs_dir = Path(runs_dir)
    experiments_dir = Path(experiments_dir)
    root_dir = experiments_dir.parent
    registry: dict[str, JSON] = {}

    for path in sorted(runs_dir.rglob("*.json")) if runs_dir.exists() else []:
        data = _read_json(path)
        if not data or data.get("sweep_type") == "solve_strategy_sweep":
            continue
        model_path = data.get("model_path")
        if not model_path:
            continue
        item = _entry_for_model(registry, str(model_path), root_dir=root_dir)
        _merge_entry(
            item,
            {
                "label": _model_display_label(model_path),
                "source_type": "training_run",
                "source_path": _display_path(path),
                "best_val_accuracy": data.get("best_val_accuracy"),
                "best_val_mrr": data.get("best_val_mrr"),
                "test_accuracy": _nested_get(data, "accuracy", "test"),
                "ranking_weight": data.get("ranking_weight"),
                "checkpoint_metric": data.get("checkpoint_metric"),
                "completed_epochs": data.get("completed_epochs"),
                "epochs": data.get("epochs"),
                "status": data.get("status"),
                "hidden_size": data.get("hidden_size"),
                "learning_rate": data.get("learning_rate"),
                "splits_dir": data.get("splits_dir"),
                "run_log_path": data.get("run_log_path", _display_path(path)),
            },
        )

    for path in sorted(experiments_dir.glob("champion*.json")) if experiments_dir.exists() else []:
        data = _read_json(path)
        if not data or data.get("champion_type") != "wordoku_solver_champion":
            continue
        model_path = _nested_get(data, "model", "path")
        if not model_path:
            continue
        item = _entry_for_model(registry, str(model_path), root_dir=root_dir)
        _merge_entry(
            item,
            {
                "label": _champion_model_label(model_path, _nested_get(data, "solver", "beam_width")),
                "source_type": "champion",
                "source_path": _display_path(path),
                "champion_solve_rate": _nested_get(data, "result", "solve_rate"),
                "champion_solved_count": _nested_get(data, "result", "solved_count"),
                "champion_record_count": _nested_get(data, "result", "record_count"),
                "test_solve_rate": _nested_get(data, "result", "solve_rate"),
                "beam_width": _nested_get(data, "solver", "beam_width"),
                "max_nodes": _nested_get(data, "solver", "max_nodes"),
                "temperature": _nested_get(data, "solver", "temperature"),
                "raw_path": _nested_get(data, "dataset", "raw_path"),
                "ids_from_examples": _nested_get(data, "dataset", "ids_from_examples"),
                "status": "champion",
            },
        )

    frozen = experiments_dir / MANIFEST.relative_to("experiments")
    if frozen.exists():
        manifest = load_manifest(frozen)
        validation = read(verified(manifest["validation"]))
        for name, checkpoint in validation["checkpoints"].items():
            path = verified(checkpoint)
            log = read(verified(manifest["logs"][name]))
            entry = _entry_for_model(registry, str(path), root_dir=root_dir)
            entry.update(
                label="H256 · train-only mining" if name == "augmented" else "H256 · base",
                status="selected" if name == manifest["selected"] else "complete",
                completed_epochs=log["completed_epochs"],
                best_val_accuracy=log["best_val_accuracy"],
            )

    for path in sorted(experiments_dir.rglob("*.pt")) if experiments_dir.exists() else []:
        key = str(path)
        matching_key = _matching_model_key(registry, path, root_dir)
        item = registry.get(matching_key) if matching_key else None
        if item is None:
            item = _entry_for_model(registry, key, root_dir=root_dir)
        _merge_entry(
            item,
            {
                "label": item.get("label") or _model_display_label(path),
                "source_type": "checkpoint",
                "source_path": _display_path(path),
                "status": item.get("status") or "checkpoint",
                "model_exists": True,
            },
        )

    models = sorted(
        registry.values(),
        key=lambda item: (
            item.get("status") != "selected",
            item.get("champion_solve_rate") is None,
            -(item.get("champion_solve_rate") or item.get("test_solve_rate") or 0),
            -(item.get("best_val_mrr") or item.get("best_val_accuracy") or 0),
            item.get("label") or "",
        ),
    )
    return models


def discover_sweeps(runs_dir: str | Path) -> list[JSON]:
    """Load solve strategy sweeps and expose the best result for each."""
    runs_dir = Path(runs_dir)
    sweeps: list[JSON] = []
    for path in sorted(runs_dir.rglob("*.json")) if runs_dir.exists() else []:
        data = _read_json(path)
        if not data or data.get("sweep_type") != "solve_strategy_sweep":
            continue
        results = data.get("results") or []
        best = max(
            results,
            key=lambda row: (row.get("solve_rate") or 0, row.get("solved_count") or 0),
            default=None,
        )
        sweeps.append(
            {
                "label": path.stem,
                "source_path": _display_path(path),
                "model_path": data.get("model_path"),
                "temperature": data.get("temperature"),
                "record_count": data.get("record_count"),
                "config_count": len(data.get("configs") or []),
                "best_result": best,
                "modified_at": path.stat().st_mtime,
            }
        )
    return sorted(sweeps, key=lambda row: row["modified_at"], reverse=True)


def discover_model_differences(
    runs_dir: str | Path,
    experiments_dir: str | Path,
    project_root: str | Path | None = None,
) -> JSON:
    runs_dir = Path(runs_dir)
    experiments_dir = Path(experiments_dir)
    root = Path(project_root).resolve() if project_root is not None else experiments_dir.parent.resolve()
    frozen = experiments_dir / MANIFEST.relative_to("experiments")
    if frozen.exists():
        manifest = load_manifest(frozen)
        validation = read(verified(manifest["validation"]))
        models = validation["checkpoints"]
        name = validation["selected"]
        other = next(k for k in models if k != name)
        results = validation["results"]
        selected, challenger = (results[f"{k}-adaptive"] for k in (name,other))
        misses, others = set(selected["misses"]), set(challenger["misses"])
        return dict(
            validation_path=manifest["validation_data"]["path"],
            baseline=dict(label=f"H256 {name}", model_path=models[name]["path"],
                          solve_count=selected["solved_count"],record_count=selected["record_count"]),
            challengers=[dict(label=f"H256 {other}",model_path=models[other]["path"],
                              helps_baseline_count=len(misses-others), hurts_baseline_count=len(others-misses))],
            interesting_puzzles=dict(disagreements=sorted(misses^others),
                                     baseline_misses_helped=sorted(misses-others),none_solved=sorted(misses&others)),
            union_gain_over_baseline=len(misses-others),
            union_solved_count=selected["record_count"]-len(misses&others),
            all_solved_count=selected["record_count"]-len(misses|others),none_solved_count=len(misses&others))
    baseline = latest_champion(experiments_dir)
    sweeps = discover_sweeps(runs_dir)
    reports = [_load_sweep_report(sweep, runs_dir, root) for sweep in sweeps]
    reports = [report for report in reports if report is not None]
    if not reports:
        return {"baseline": baseline, "challengers": [], "interesting_puzzles": {"disagreements": [], "baseline_misses_helped": [], "none_solved": []}, "union_solved_count": 0, "union_gain_over_baseline": 0, "all_solved_count": 0, "none_solved_count": 0}

    baseline_path = (baseline or {}).get("model_path") if baseline else None
    chosen_baseline = {
        "label": (baseline or {}).get("model_label") or _model_display_label(baseline_path or "") or "Baseline",
        "model_path": baseline_path or "",
        "solved_count": (baseline or {}).get("solve_count") or 0,
        "record_count": (baseline or {}).get("record_count") or 0,
        "source_path": (baseline or {}).get("source_path"),
        "report_path": (baseline or {}).get("report_path"),
        "solved_ids": [],
        "none_solved_ids": [],
    }
    baseline_report = None
    if baseline_path:
        for report in reports:
            if report["model_path"] == baseline_path:
                baseline_report = report
                chosen_baseline["solved_count"] = report.get("solved_count") or chosen_baseline["solved_count"]
                chosen_baseline["record_count"] = report.get("record_count") or chosen_baseline["record_count"]
                chosen_baseline["report_path"] = report.get("report_path")
                chosen_baseline["solved_ids"] = report.get("solved_ids") or []
                chosen_baseline["none_solved_ids"] = report.get("none_solved_ids") or []
                break
        if baseline_report is None:
            for candidate in sorted(runs_dir.rglob("*champion*report*.json")):
                data = _read_json(candidate)
                if not data:
                    continue
                records = data.get("records") or []
                chosen_baseline["report_path"] = _display_path(candidate)
                chosen_baseline["solved_ids"] = [str(row.get("id") or row.get("puzzle_id") or row.get("record_id")) for row in records if row.get("solved") or row.get("status") == "solved"]
                chosen_baseline["none_solved_ids"] = [str(row.get("id") or row.get("puzzle_id") or row.get("record_id")) for row in records if not row.get("solved") and row.get("status") in {"failed", "stuck", "none"}]
                chosen_baseline["solved_count"] = len(chosen_baseline["solved_ids"])
                chosen_baseline["record_count"] = len(records)
                break
    if not baseline and reports:
        chosen_baseline = max(reports, key=lambda row: (row.get("solved_count") or 0, row.get("solve_rate") or 0))
        baseline_report = chosen_baseline

    challenger_rows = []
    union_ids: set[str] = set()
    none_solved: list[str] = []
    disagreements: list[str] = []
    baseline_misses_helped: list[str] = []
    baseline_solved = set(chosen_baseline.get("solved_ids") or [])
    for report in reports:
        solved_ids = set(report.get("solved_ids") or [])
        union_ids |= solved_ids
        if report["model_path"] == chosen_baseline["model_path"]:
            continue
        helps = sorted(solved_ids - baseline_solved)
        hurts = sorted(baseline_solved - solved_ids)
        diff_ids = sorted(solved_ids ^ baseline_solved)
        none = sorted(report.get("none_solved_ids") or [])
        if helps:
            baseline_misses_helped.extend(helps)
        if diff_ids:
            disagreements.extend(diff_ids)
        if none:
            none_solved.extend(none)
        challenger_rows.append({
            "label": report["label"],
            "model_path": report["model_path"],
            "solve_count": report["solved_count"],
            "record_count": report["record_count"],
            "solved_diff_count": len(diff_ids),
            "status_diff_count": len(diff_ids),
            "filled_diff_count": len(diff_ids),
            "helps_baseline_count": len(helps),
            "hurts_baseline_count": len(hurts),
            "helps_baseline_ids": helps[:50],
            "hurts_baseline_ids": hurts[:50],
            "duplicate_level": "near_duplicate" if len(diff_ids) <= 2 and len(helps) == 0 else "interesting",
            "report_path": report.get("report_path"),
            "sweep_path": report.get("source_path"),
        })

    challenger_rows.sort(key=lambda row: (row["duplicate_level"] == "near_duplicate", -(row["helps_baseline_count"] + row["solved_diff_count"]), row["label"]))
    union_solved = len(union_ids)
    return {
        "baseline": {
            "label": chosen_baseline["label"],
            "model_path": chosen_baseline["model_path"],
            "solve_count": chosen_baseline["solved_count"],
            "record_count": chosen_baseline["record_count"],
            "source_path": chosen_baseline.get("source_path"),
            "report_path": chosen_baseline.get("report_path"),
        },
        "challengers": challenger_rows,
        "interesting_puzzles": {
            "disagreements": disagreements[:100],
            "baseline_misses_helped": baseline_misses_helped[:100],
            "none_solved": none_solved[:100],
        },
        "union_solved_count": union_solved,
        "union_gain_over_baseline": union_solved - (chosen_baseline.get("solved_count") or 0),
        "all_solved_count": len(set.intersection(*(set(r.get("solved_ids") or []) for r in reports))) if reports else 0,
        "none_solved_count": len(set.intersection(*(set(r.get("none_solved_ids") or []) for r in reports))) if reports else 0,
    }


def _load_sweep_report(sweep: JSON, runs_dir: Path, project_root: Path) -> JSON | None:
    candidates = []
    report_path = sweep.get("report_path") or sweep.get("best_result", {}).get("report_path")
    if report_path:
        candidates.append(_resolve_path(report_path, project_root))
    source = sweep.get("source_path")
    if source:
        source_stem = Path(source).stem
        candidates.append(runs_dir / (source_stem + "_report.json"))
        candidates.append(runs_dir / Path(source).name)
    for candidate in candidates:
        data = _read_json(candidate)
        if not data:
            continue
        records = data.get("records") or []
        solved_ids = [str(row.get("id") or row.get("puzzle_id") or row.get("record_id")) for row in records if row.get("solved") or row.get("status") == "solved"]
        none_solved_ids = [str(row.get("id") or row.get("puzzle_id") or row.get("record_id")) for row in records if not row.get("solved") and row.get("status") in {"failed", "stuck", "none"}]
        return {
            "label": sweep.get("label"),
            "model_path": sweep.get("model_path"),
            "solve_count": (sweep.get("best_result") or {}).get("solved_count") or len(solved_ids),
            "solved_count": (sweep.get("best_result") or {}).get("solved_count") or len(solved_ids),
            "record_count": (sweep.get("best_result") or {}).get("record_count") or len(records),
            "source_path": sweep.get("source_path"),
            "report_path": _display_path(candidate),
            "solved_ids": solved_ids,
            "none_solved_ids": none_solved_ids,
        }
    return None


def discover_paths(root_dir: str | Path | None = None) -> JSON:
    """Find convenient raw JSONL files and train/val split directories."""
    root = Path(root_dir or Path.cwd())
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    raw_paths = [_display_path(path) for path in sorted(raw_dir.glob("*.jsonl"))] if raw_dir.exists() else []
    if (root / MANIFEST).exists():
        manifest = load_manifest(root / MANIFEST)
        for key in ("demo", "validation_data"):
            raw_paths.append(_display_path(verified(manifest[key])))
    split_dirs: list[str] = []
    if processed_dir.exists():
        for train_path in sorted(processed_dir.rglob("train.jsonl")):
            split_dir = train_path.parent
            if (split_dir / "val.jsonl").exists():
                split_dirs.append(_display_path(split_dir))
    return {"raw_paths": raw_paths, "split_dirs": split_dirs}


ARENA_DIFFICULTIES = {"easy", "medium", "hard", "target-23", "target-27", "target-32"}


def discover_arena_puzzles(
    raw_path: str,
    *,
    project_root: str | Path,
    limit: int = 100,
    difficulty: str | None = None,
    allowed_ids: set[str] | None = None,
) -> list[JSON]:
    """Return lightweight puzzle choices from a raw JSONL dataset."""
    limit = _positive_int(limit, "limit")
    if limit > 500:
        raise ValueError("limit must be at most 500")
    if difficulty is not None and difficulty not in ARENA_DIFFICULTIES:
        raise ValueError("unknown puzzle difficulty")
    resolved = _resolve_project_file(raw_path, project_root, "raw_path")
    choices: list[JSON] = []
    scanned = 0
    for index, record in enumerate(load_jsonl(resolved)):
        scanned += 1
        if scanned > 100000:
            break
        if not isinstance(record, dict):
            continue
        if difficulty and record.get("difficulty") != difficulty:
            continue
        if allowed_ids is not None and record["id"] not in allowed_ids:
            continue
        choices.append(_arena_puzzle_choice(record, index))
        if len(choices) >= limit:
            break
    return choices


def compare_arena(params: JSON, *, project_root: str | Path) -> JSON:
    """Trace two models on exactly one puzzle for Arena replay."""
    project_root = Path(project_root).resolve()
    raw_path = _required_text(params, "raw_path")
    resolved_raw = _resolve_project_file(raw_path, project_root, "raw_path")
    model_a_path = _required_text(params, "model_a_path")
    model_b_path = _required_text(params, "model_b_path")
    resolved_a = _resolve_project_file(model_a_path, project_root, "model_a_path", allowed_suffixes={".pt", ".json"})
    resolved_b = _resolve_project_file(model_b_path, project_root, "model_b_path", allowed_suffixes={".pt", ".json"})
    model_a_label = _optional_text(params, "model_a_label") or _model_display_label(model_a_path)
    model_b_label = _optional_text(params, "model_b_label") or _model_display_label(model_b_path)
    strategy = _optional_text(params, "strategy") or "greedy"
    if strategy not in {"greedy", "beam", "adaptive_beam"}:
        raise ValueError("strategy must be greedy, beam or adaptive_beam")
    beam_width = _positive_int(params.get("beam_width", 8), "beam_width")
    if beam_width > 64:
        raise ValueError("beam_width must be at most 64")
    max_nodes = _positive_int(params.get("max_nodes", 2000), "max_nodes")
    if max_nodes > 20000:
        raise ValueError("max_nodes must be at most 20000")
    temperature = _positive_float(params.get("temperature", 1.0), "temperature")
    if temperature > 10:
        raise ValueError("temperature must be at most 10")
    max_steps = _positive_int(params.get("max_steps", 81), "max_steps")
    if max_steps > 200:
        raise ValueError("max_steps must be at most 200")
    max_events = _positive_int(params.get("max_events", 120), "max_events")
    if max_events > 300:
        raise ValueError("max_events must be at most 300")
    device = _optional_text(params, "device") or "cpu"

    adaptive = {}
    source_warning = None
    if strategy == "adaptive_beam":
        manifest = load_manifest(project_root / MANIFEST)
        source_warning = check_replay_sources(manifest)
        adaptive = demo_configs(manifest, ["mlp-adaptive"])[0]["settings"]
        max_steps = adaptive["max_steps"]
        temperature = manifest["temperature"]
        device = manifest["environment"]["device"]

    record, source_index = _select_arena_record(
        resolved_raw,
        params,
        difficulty=_optional_text(params, "difficulty"),
    )
    try:
        predictor_a = _predictor_for_arena_model(resolved_a, device_name=device)
        predictor_b = _predictor_for_arena_model(resolved_b, device_name=device)
        trace_kwargs = {
            "model_label": model_a_label,
            "strategy": strategy,
            "temperature": temperature,
            "beam_width": beam_width,
            "max_nodes": max_nodes,
            "max_steps": max_steps,
            "max_events": max_events,
            "include_search": True,
            "max_search_events": 80,
            "sample_each_attempt": True,
            **adaptive,
        }
        trace_a = trace_record(record, predictor_a, **trace_kwargs)
        trace_b = trace_record(record, predictor_b, **{**trace_kwargs,"model_label":model_b_label})
    except ModuleNotFoundError as error:
        raise ValueError(f"Could not load model: {error}") from error
    except (OSError, ValueError) as error:
        raise ValueError(str(error)) from error

    puzzle = trace_a.get("puzzle") or _arena_puzzle_choice(record, source_index)
    puzzle["source_index"] = source_index
    return {
        "payload_type": "wordoku_arena_compare",
        "source_warning": source_warning,
        "generated_at": _now_iso(),
        "raw_path": raw_path,
        "puzzle": puzzle,
        "settings": {
            "strategy": strategy,
            "beam_width": beam_width if strategy == "beam" else None,
            "max_nodes": max_nodes if strategy == "beam" else None,
            "temperature": temperature,
            "max_steps": max_steps,
            "max_events": max_events,
            "device": device,
            **adaptive,
        },
        "runs": [
            {
                "id": "model-a",
                "model": {"label": model_a_label, "path": model_a_path},
                "trace": trace_a,
            },
            {
                "id": "model-b",
                "model": {"label": model_b_label, "path": model_b_path},
                "trace": trace_b,
            },
        ],
    }


def latest_champion(experiments_dir: str | Path) -> JSON | None:
    experiments_dir = Path(experiments_dir)
    frozen = experiments_dir / MANIFEST.relative_to("experiments")
    if frozen.exists():
        selected = frozen_result(frozen)
        score = selected["result"]
        return dict(
            result_label="Frozen benchmark",
            checkpoint_provenance=selected["checkpoint_provenance"],
            source_path=str(frozen), model_path=selected["model"]["path"],
            model_label="Neural policy", solver_summary=selected["summary"],
            solved_count=score["solved_count"], record_count=score["record_count"],
            solve_rate=score["solve_rate"], temperature=selected["solver"]["temperature"],
        )
    champions = []
    for path in sorted(experiments_dir.glob("champion*.json")) if experiments_dir.exists() else []:
        data = _read_json(path)
        if data and data.get("champion_type") == "wordoku_solver_champion":
            champions.append((path.stat().st_mtime, path, data))
    if not champions:
        return None
    _, path, data = max(champions, key=lambda item: item[0])
    solver_strategy = _nested_get(data, "solver", "strategy")
    beam_width = _nested_get(data, "solver", "beam_width")
    max_nodes = _nested_get(data, "solver", "max_nodes")
    attempts = (
        _nested_get(data, "solver", "adaptive_attempts")
        or _nested_get(data, "solver", "attempts")
        or _nested_get(data, "solver", "beam_attempts")
        or []
    )
    if solver_strategy == "adaptive_beam":
        if isinstance(attempts, list) and attempts:
            beams = []
            for attempt in attempts:
                if isinstance(attempt, dict):
                    beams.append(str(attempt.get("beam_width") or attempt.get("beam") or "?"))
                elif isinstance(attempt, (list, tuple)) and attempt:
                    beams.append(str(attempt[0]))
                else:
                    beams.append(str(attempt))
            solver_summary = "adaptive beam " + "→".join(beams)
        else:
            solver_summary = "adaptive beam"
    elif solver_strategy == "beam":
        solver_summary = f"beam {beam_width} · {max_nodes} nodes"
    else:
        solver_summary = str(solver_strategy or "strategy")
    return {
        "result_label": "Archived champion",
        "source_path": _display_path(path),
        "model_path": _nested_get(data, "model", "path"),
        "model_label": _champion_model_label(_nested_get(data, "model", "path") or "", _nested_get(data, "solver", "beam_width")),
        "solve_rate": _nested_get(data, "result", "solve_rate"),
        "solved_count": _nested_get(data, "result", "solved_count"),
        "record_count": _nested_get(data, "result", "record_count"),
        "beam_width": _nested_get(data, "solver", "beam_width"),
        "max_nodes": _nested_get(data, "solver", "max_nodes"),
        "temperature": _nested_get(data, "solver", "temperature"),
        "solver_summary": solver_summary,
        "raw_path": _nested_get(data, "dataset", "raw_path"),
        "ids_from_examples": _nested_get(data, "dataset", "ids_from_examples"),
    }


def build_head_to_head_commands(params: JSON, runs_dir: str | Path, job_id: str) -> list[JSON]:
    """Build two solve-sweep subprocess commands for a fair comparison."""
    runs_dir = Path(runs_dir)
    model_a = _required_text(params, "model_a_path")
    model_b = _required_text(params, "model_b_path")
    raw_path = _required_text(params, "raw_path")
    ids_from_examples = _optional_text(params, "ids_from_examples")
    beam_width = _positive_int(params.get("beam_width", 8), "beam_width")
    if beam_width > 256:
        raise ValueError("beam_width must be at most 256")
    max_nodes = _positive_int(params.get("max_nodes", 2000), "max_nodes")
    if max_nodes > 100000:
        raise ValueError("max_nodes must be at most 100000")
    limit = _optional_positive_int(params.get("limit"), "limit")
    if limit is not None and limit > 100000:
        raise ValueError("limit must be at most 100000")
    temperature = _positive_float(params.get("temperature", 1.0), "temperature")
    device = _optional_text(params, "device") or "cpu"
    job_dir = runs_dir / "lab" / job_id

    commands = []
    for slot, model_path in (("a", model_a), ("b", model_b)):
        stem = _safe_stem(Path(model_path).stem or f"model_{slot}")
        output_path = job_dir / f"model_{slot}_{stem}_solve_sweep.json"
        markdown_path = job_dir / f"model_{slot}_{stem}_solve_sweep.md"
        reports_dir = job_dir / f"model_{slot}_{stem}_reports"
        cmd = [
            sys.executable,
            "-m",
            "wordoku_ai.solve_sweep",
            raw_path,
            "--model-path",
            model_path,
            "--output-path",
            str(output_path),
            "--markdown-path",
            str(markdown_path),
            "--reports-dir",
            str(reports_dir),
            "--config",
            f"beam:{beam_width}:{max_nodes}",
            "--prune-contradictions",
            "--temperature",
            str(temperature),
            "--device",
            device,
            "--no-progress",
        ]
        if ids_from_examples:
            cmd.extend(["--ids-from-examples", ids_from_examples])
        if limit is not None:
            cmd.extend(["--limit", str(limit)])
        commands.append(
            {
                "label": f"Model {slot.upper()}",
                "model_path": model_path,
                "cmd": cmd,
                "output_path": str(output_path),
                "markdown_path": str(markdown_path),
                "reports_dir": str(reports_dir),
                "log_path": str(job_dir / f"model_{slot}_{stem}.log"),
            }
        )
    return commands


def build_training_commands(params: JSON, runs_dir: str | Path, job_id: str) -> list[JSON]:
    """Build one train_torch subprocess command from a compact h256 config."""
    runs_dir = Path(runs_dir)
    splits_dir = _required_text(params, "splits_dir")
    epochs = _positive_int(params.get("epochs", 5), "epochs")
    if epochs > 200:
        raise ValueError("epochs must be at most 200")
    batch_size = _positive_int(params.get("batch_size", 256), "batch_size")
    if batch_size > 8192:
        raise ValueError("batch_size must be at most 8192")
    hidden_size = _positive_int(params.get("hidden_size", 256), "hidden_size")
    if hidden_size > 4096:
        raise ValueError("hidden_size must be at most 4096")
    learning_rate = _positive_float(params.get("learning_rate", 0.001), "learning_rate")
    if learning_rate > 1:
        raise ValueError("learning_rate must be at most 1")
    ranking_weight = _nonnegative_float(params.get("ranking_weight", 0.0), "ranking_weight")
    if ranking_weight > 10:
        raise ValueError("ranking_weight must be at most 10")
    ranking_margin = _nonnegative_float(params.get("ranking_margin", 0.0), "ranking_margin")
    if ranking_margin > 100:
        raise ValueError("ranking_margin must be at most 100")
    checkpoint_metric = _optional_text(params, "checkpoint_metric") or "val_accuracy"
    if checkpoint_metric not in {"val_accuracy", "val_mrr"}:
        raise ValueError("checkpoint_metric must be val_accuracy or val_mrr")
    device = _optional_text(params, "device") or "cpu"
    seed = _parse_int(params.get("seed", 0), "seed")
    prefix = _safe_stem(_optional_text(params, "output_prefix") or "lab_h256_train")
    job_dir = runs_dir / "lab" / job_id
    model_path = job_dir / f"{prefix}_model.pt"
    run_log_path = job_dir / f"{prefix}.json"
    live_report_path = job_dir / f"{prefix}_live.html"
    cmd = [
        sys.executable,
        "-m",
        "wordoku_ai.train_torch",
        splits_dir,
        "--model-path",
        str(model_path),
        "--run-log-path",
        str(run_log_path),
        "--live-report-path",
        str(live_report_path),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--hidden-size",
        str(hidden_size),
        "--learning-rate",
        str(learning_rate),
        "--ranking-weight",
        str(ranking_weight),
        "--ranking-margin",
        str(ranking_margin),
        "--checkpoint-metric",
        checkpoint_metric,
        "--device",
        device,
        "--seed",
        str(seed),
        "--no-progress",
    ]
    return [
        {
            "label": "Training",
            "cmd": cmd,
            "model_path": str(model_path),
            "run_log_path": str(run_log_path),
            "live_report_path": str(live_report_path),
            "log_path": str(job_dir / f"{prefix}.log"),
        }
    ]


class JobManager:
    """Small in-memory job registry for local lab subprocesses."""

    def __init__(
        self,
        runs_dir: str | Path,
        *,
        project_root: str | Path | None = None,
        runner: Runner | None = None,
        autostart: bool = True,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self.project_root = Path(project_root).resolve() if project_root is not None else self.runs_dir.parent.resolve()
        self.runner = runner or _run_commands
        self.autostart = autostart
        self._jobs: dict[str, JSON] = {}
        self._lock = threading.Lock()

    def shutdown(self) -> None:
        with self._lock:
            job_ids = list(self._jobs)
        for job_id in job_ids:
            self._terminate_active_process(job_id)

    def _terminate_active_process(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            proc = job.get("active_process") if job else None
        if proc is None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
        except Exception:
            pass

    def set_started(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job["status"] = "running"
            job["started_at"] = _now_iso()

    def set_current_step(self, job_id: str, step: str) -> None:
        with self._lock:
            self._jobs[job_id]["current_step"] = step

    def set_active_process(self, job_id: str, proc: subprocess.Popen[Any] | None) -> None:
        with self._lock:
            self._jobs[job_id]["active_process"] = proc

    def record_step_result(self, job_id: str, command: JSON, *, returncode: int, seconds: float) -> None:
        with self._lock:
            job = self._jobs[job_id]
            command["returncode"] = returncode
            command["seconds"] = seconds
            job["completed_steps"] = int(job.get("completed_steps") or 0) + 1

    def fail_job(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job["status"] = "failed"
            job["error"] = error
            job["ended_at"] = _now_iso()
            job["active_process"] = None

    def complete_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if job.get("status") not in {"failed", "cancelled"}:
                job["status"] = "complete"
                job["ended_at"] = _now_iso()
            job["active_process"] = None

    def list_jobs(self) -> list[JSON]:
        with self._lock:
            return sorted((_public_job(job) for job in self._jobs.values()), key=lambda job: job["created_at"], reverse=True)

    def get_job(self, job_id: str) -> JSON | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return _public_job(job) if job else None

    def start_head_to_head(self, params: JSON) -> JSON:
        job_id = _new_job_id()
        commands = build_head_to_head_commands(params, self.runs_dir, job_id)
        return self._register_job(job_id, "head_to_head", params, commands)

    def start_training(self, params: JSON) -> JSON:
        job_id = _new_job_id()
        commands = build_training_commands(params, self.runs_dir, job_id)
        return self._register_job(job_id, "training", params, commands)

    def _register_job(self, job_id: str, kind: str, params: JSON, commands: list[JSON]) -> JSON:
        with self._lock:
            if any(job["status"] in {"queued", "running"} for job in self._jobs.values()):
                raise BusyError("Another lab job is already running. Wait for it to finish before starting a new one.")
            job = {
                "id": job_id,
                "kind": kind,
                "status": "queued",
                "params": params,
                "commands": commands,
                "created_at": _now_iso(),
                "started_at": None,
                "ended_at": None,
                "current_step": None,
                "error": None,
                "active_process": None,
                "completed_steps": 0,
            }
            self._jobs[job_id] = job
        if self.autostart:
            thread = threading.Thread(target=self._run_job, args=(job_id,))
            thread.start()
        return _public_job(job)

    def _run_job(self, job_id: str) -> None:
        self.set_started(job_id)
        try:
            self.runner(self._jobs[job_id]["commands"], job_id, self)
        except Exception as error:  # pragma: no cover - defensive job bookkeeping
            self.fail_job(job_id, str(error))
            return
        self.complete_job(job_id)


def make_handler(
    *,
    runs_dir: str | Path,
    experiments_dir: str | Path,
    lab_token: str,
    project_root: str | Path | None = None,
    job_manager: JobManager | None = None,
):
    runs_dir = Path(runs_dir)
    experiments_dir = Path(experiments_dir)
    effective_root = Path(project_root).resolve() if project_root is not None else experiments_dir.parent.resolve()
    manager = job_manager or JobManager(runs_dir, project_root=effective_root)
    arena_lock = threading.Lock()

    class LabHandler(BaseHTTPRequestHandler):
        server_version = "WordokuLab/0.1"

        def _is_same_origin(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin:
                return True
            host = self.headers.get("Host")
            if not host:
                return False
            origin_host = urlparse(origin).netloc
            return origin_host == host

        def _require_post_guards(self) -> None:
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                self._send_json({"error": "Content-Type must be application/json"}, status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                raise StopIteration
            if not self._is_same_origin():
                self._send_json({"error": "Cross-origin requests are not allowed"}, status=HTTPStatus.FORBIDDEN)
                raise StopIteration
            if self.headers.get("X-Wordoku-Lab-Token") != lab_token:
                self._send_json({"error": "Missing or invalid lab token"}, status=HTTPStatus.FORBIDDEN)
                raise StopIteration

        def do_GET(self) -> None:  # noqa: N802 - http.server hook
            parsed = urlparse(self.path)
            route = parsed.path
            if route == "/":
                self._send_text(INDEX_HTML.replace("__WORDOKU_LAB_TOKEN__", lab_token), "text/html; charset=utf-8")
                return
            assets = {"/replay/index.html":"text/html","/replay/styles.css":"text/css",
                      "/replay/app.js":"application/javascript","/replay/simulator-data.js":"application/javascript"}
            if route in assets:
                name = Path(route).name
                folder = "experiments/simulator" if name=="simulator-data.js" else "simulator_static"
                path = effective_root / folder / name
                if not path.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Replay missing")
                    return
                self._send_text(path.read_text(),assets[route]+"; charset=utf-8")
                return
            if route == "/styles.css":
                self._send_text(STYLES_CSS, "text/css; charset=utf-8")
                return
            if route == "/app.js":
                self._send_text(APP_JS, "application/javascript; charset=utf-8")
                return
            if route == "/api/models":
                self._send_json({"models": discover_model_registry(runs_dir, experiments_dir)})
                return
            if route == "/api/sweeps":
                self._send_json({"sweeps": discover_sweeps(runs_dir)})
                return
            if route == "/api/paths":
                self._send_json(discover_paths(manager.project_root))
                return
            if route == "/api/differences":
                self._send_json(discover_model_differences(runs_dir, experiments_dir, manager.project_root))
                return
            if route == "/api/arena/puzzles":
                if self.headers.get("X-Wordoku-Lab-Token") != lab_token:
                    self._send_json({"error": "Missing or invalid lab token"}, status=HTTPStatus.FORBIDDEN)
                    return
                try:
                    query = parse_qs(parsed.query)
                    raw_path = _query_one(query, "raw_path")
                    mode = _query_optional(query, "mode") or "all"
                    limit = _parse_int(_query_optional(query, "limit") or "100", "limit")
                    difficulty = _query_optional(query, "difficulty") or None
                    if mode not in {"all", "disagreements", "baseline_misses_helped", "none_solved"}:
                        raise ValueError("mode must be all, disagreements, baseline_misses_helped, or none_solved")
                    allowed = None
                    if mode != "all":
                        differences = discover_model_differences(runs_dir, experiments_dir, manager.project_root)
                        allowed = set(differences["interesting_puzzles"][mode])
                    puzzles = discover_arena_puzzles(
                        raw_path,
                        project_root=manager.project_root,
                        limit=limit,
                        difficulty=difficulty,
                        allowed_ids=allowed,
                    )
                except (OSError, ValueError) as error:
                    self._send_json({"error": str(error)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"puzzles": puzzles})
                return
            if route == "/api/jobs":
                self._send_json({"jobs": manager.list_jobs()})
                return
            if route.startswith("/api/jobs/"):
                job_id = route.rsplit("/", 1)[-1]
                job = manager.get_job(job_id)
                if job is None:
                    self._send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
                else:
                    self._send_json({"job": job})
                return
            if route == "/api/overview":
                models = discover_model_registry(runs_dir, experiments_dir)
                sweeps = discover_sweeps(runs_dir)
                jobs = manager.list_jobs()
                self._send_json(
                    {
                        "champion": latest_champion(experiments_dir),
                        "model_count": len(models),
                        "sweep_count": len(sweeps),
                        "running_jobs": sum(1 for job in jobs if job["status"] in {"queued", "running"}),
                    }
                )
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802 - http.server hook
            route = urlparse(self.path).path
            try:
                self._require_post_guards()
                body = self._read_json_body()
                if route == "/api/head-to-head":
                    job = manager.start_head_to_head(body)
                    self._send_json({"job": job}, status=HTTPStatus.ACCEPTED)
                    return
                if route == "/api/train":
                    job = manager.start_training(body)
                    self._send_json({"job": job}, status=HTTPStatus.ACCEPTED)
                    return
                if route == "/api/arena/compare":
                    if not arena_lock.acquire(blocking=False):
                        self._send_json({"error": "Another arena compare is already running."}, status=HTTPStatus.CONFLICT)
                        return
                    try:
                        payload = compare_arena(body, project_root=manager.project_root)
                        self._send_json({"arena": payload})
                        return
                    finally:
                        arena_lock.release()
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except BusyError as error:
                self._send_json({"error": str(error)}, status=HTTPStatus.CONFLICT)
            except StopIteration:
                return
            except (json.JSONDecodeError, ValueError) as error:
                self._send_json({"error": str(error)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as error:
                self._send_json({"error": f"Lab request failed: {error}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_json_body(self) -> JSON:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1_000_000:
                raise ValueError("Request body is too large")
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(data, dict):
                raise ValueError("Request body must be a JSON object")
            return data

        def _send_text(self, text: str, content_type: str) -> None:
            payload = text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, data: JSON, status: HTTPStatus = HTTPStatus.OK) -> None:
            payload = json.dumps(data, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return LabHandler


def serve(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    runs_dir: str | Path = "experiments/runs",
    experiments_dir: str | Path = "experiments",
    project_root: str | Path = ".",
) -> None:
    project_root = Path(project_root).resolve()
    runs_dir = _resolve_path(runs_dir, project_root)
    experiments_dir = _resolve_path(experiments_dir, project_root)
    lab_token = secrets.token_urlsafe(24)
    lab_manager = JobManager(runs_dir, project_root=project_root)
    handler = make_handler(runs_dir=runs_dir, experiments_dir=experiments_dir, lab_token=lab_token, project_root=project_root, job_manager=lab_manager)
    server = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{server.server_port}/"
    print(f"Wordoku Lab running at {url}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Wordoku Lab.")
    finally:
        lab_manager.shutdown()
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the local Wordoku Lab web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host; default: 127.0.0.1")
    parser.add_argument("--port", type=int, default=8765, help="Bind port; default: 8765")
    parser.add_argument("--runs-dir", default="experiments/runs", help="Directory containing run JSON files")
    parser.add_argument("--experiments-dir", default="experiments", help="Directory containing champions and checkpoints")
    parser.add_argument("--project-root", default=".", help="Project root used to resolve relative lab paths")
    args = parser.parse_args(argv)
    serve(host=args.host, port=args.port, runs_dir=args.runs_dir, experiments_dir=args.experiments_dir, project_root=args.project_root)
    return 0


def _run_commands(commands: list[JSON], job_id: str, manager: JobManager) -> None:
    for index, command in enumerate(commands, start=1):
        manager.set_current_step(job_id, command["label"])
        log_path = Path(command["log_path"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as log_file:
            log_file.write("$ " + " ".join(command["cmd"]) + "\n\n")
            proc = subprocess.Popen(
                command["cmd"],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=manager.project_root,
            )
            manager.set_active_process(job_id, proc)
            result = proc.wait()
            manager.set_active_process(job_id, None)
        manager.record_step_result(job_id, command, returncode=result, seconds=time.perf_counter() - started)
        if result != 0:
            error = f"{command['label']} exited with code {result}. See {log_path}."
            manager.fail_job(job_id, error)
            raise RuntimeError(error)


def _arena_puzzle_choice(record: JSON, source_index: int) -> JSON:
    puzzle_value = record.get("puzzle")
    puzzle = puzzle_value if isinstance(puzzle_value, dict) else {}
    cells_value = puzzle.get("cells")
    cells = cells_value if isinstance(cells_value, list) else []
    given_count = puzzle.get("givenCount")
    if not isinstance(given_count, int) or isinstance(given_count, bool):
        given_count = sum(1 for value in cells if value is not None)
    word = record.get("displayWord") or record.get("word")
    return {
        "id": record.get("id", f"record-{source_index}"),
        "word": record.get("word"),
        "display_word": word,
        "difficulty": record.get("difficulty"),
        "given_count": given_count,
        "blank_count": max(0, 81 - int(given_count)),
        "source_index": source_index,
    }


def _select_arena_record(raw_path: Path, params: JSON, *, difficulty: str | None = None) -> tuple[JSON, int]:
    if difficulty is not None and difficulty not in ARENA_DIFFICULTIES:
        raise ValueError("unknown puzzle difficulty")
    puzzle_id = _optional_text(params, "puzzle_id")
    puzzle_index_value = params.get("puzzle_index")
    random_requested = _parse_bool(params.get("random", False), "random")
    if puzzle_id and puzzle_index_value not in {None, ""}:
        raise ValueError("Use puzzle_id or puzzle_index, not both")
    if puzzle_id:
        for index, record in enumerate(load_jsonl(raw_path)):
            if record.get("id") == puzzle_id:
                return record, index
        raise ValueError(f"puzzle_id not found: {puzzle_id}")
    if puzzle_index_value not in {None, ""}:
        puzzle_index = _parse_int(puzzle_index_value, "puzzle_index")
        if puzzle_index < 0:
            raise ValueError("puzzle_index must be non-negative")
        for index, record in enumerate(load_jsonl(raw_path)):
            if index == puzzle_index:
                if difficulty and record.get("difficulty") != difficulty:
                    raise ValueError("puzzle_index does not match requested difficulty")
                return record, index
        raise ValueError(f"puzzle_index not found: {puzzle_index}")

    if random_requested:
        seed_value = params.get("seed")
        rng = random.Random(_parse_int(seed_value, "seed")) if seed_value not in {None, ""} else random.SystemRandom()
        chosen_record: JSON | None = None
        chosen_index = -1
        matched = 0
        for index, record in enumerate(load_jsonl(raw_path)):
            if index >= 100000:
                break
            if difficulty is not None and record.get("difficulty") != difficulty:
                continue
            matched += 1
            if rng.randrange(matched) == 0:
                chosen_record = record
                chosen_index = index
        if chosen_record is None:
            raise ValueError("No matching puzzles found")
        return chosen_record, chosen_index
    for index, record in enumerate(load_jsonl(raw_path)):
        if index >= 100000:
            break
        if difficulty is not None and record.get("difficulty") != difficulty:
            continue
        return record, index
    raise ValueError("No matching puzzles found")


def _predictor_for_arena_model(model_path: Path, *, device_name: str):
    from wordoku_ai.simulator import _predictor_for_path

    return _predictor_for_path(model_path, device_name=device_name)


def _resolve_project_file(path_value: str, project_root: str | Path, name: str, *, allowed_suffixes: set[str] | None = None) -> Path:
    if not isinstance(path_value, str) or not path_value.strip():
        raise ValueError(f"{name} is required")
    if "\x00" in path_value:
        raise ValueError(f"{name} contains an invalid character")
    root = Path(project_root).resolve()
    candidate = Path(path_value).expanduser()
    resolved = (candidate if candidate.is_absolute() else root / candidate).resolve(strict=False)
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ValueError(f"{name} must stay inside the project root") from None
    if not resolved.exists():
        raise ValueError(f"{name} does not exist: {path_value}")
    if not resolved.is_file():
        raise ValueError(f"{name} must be a file: {path_value}")
    if allowed_suffixes is not None and resolved.suffix.lower() not in allowed_suffixes:
        raise ValueError(f"{name} must end with one of: {', '.join(sorted(allowed_suffixes))}")
    return resolved


def _query_one(query: dict[str, list[str]], key: str) -> str:
    values = query.get(key) or []
    if len(values) != 1 or not values[0].strip():
        raise ValueError(f"{key} is required")
    return values[0].strip()


def _query_optional(query: dict[str, list[str]], key: str) -> str | None:
    values = query.get(key) or []
    if not values:
        return None
    if len(values) != 1:
        raise ValueError(f"{key} must be provided once")
    value = values[0].strip()
    return value or None


def _entry_for_model(registry: dict[str, JSON], model_path: str, *, root_dir: Path) -> JSON:
    key = str(model_path)
    if key not in registry:
        resolved = _resolve_path(model_path, root_dir)
        registry[key] = {
            "label": _model_display_label(model_path),
            "model_path": str(model_path),
            "model_exists": resolved.exists(),
            "sources": [],
        }
    return registry[key]


def _merge_entry(item: JSON, incoming: JSON) -> None:
    source_type = incoming.pop("source_type", None)
    source_path = incoming.get("source_path")
    if source_type and source_path:
        source = {"type": source_type, "path": source_path}
        if source not in item["sources"]:
            item["sources"].append(source)
    for key, value in incoming.items():
        if value is not None and (item.get(key) is None or key in {"label", "status", "model_exists"}):
            item[key] = value


def _matching_model_key(registry: dict[str, JSON], path: Path, root_dir: Path) -> str | None:
    resolved = path.resolve()
    for key, item in registry.items():
        model_path = item.get("model_path") or key
        if _resolve_path(model_path, root_dir).resolve() == resolved:
            return key
    return None


def _resolve_path(path: str | Path, root_dir: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root_dir / candidate


def _read_json(path: Path) -> JSON | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _nested_get(data: JSON, *keys: str) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _display_path(path: str | Path) -> str:
    path = Path(path)
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def _label_from_path(path: str | Path) -> str:
    return _model_display_label(path)


def _model_display_label(path: str | Path) -> str:
    stem = Path(path).stem
    stem = re.sub(r"_model$", "", stem)
    lower = stem.lower()
    parts: list[str] = []

    rank_match = re.search(r"(?:^|_)rank(\d+)(?:_|$)", lower)
    if rank_match:
        digits = rank_match.group(1)
        divisor = 100 if len(digits) >= 3 else 10
        parts.append(f"Rank {int(digits) / divisor:g}")
    elif "_rank_" in f"_{lower}_":
        parts.append("Rank loss")
    elif "failure_augmented" in lower:
        parts.append("Failure-aug")

    hidden_match = re.search(r"(?:^|_)h(\d+)(?:_|$)", lower)
    if hidden_match:
        parts.append(f"h{hidden_match.group(1)}")
    elif "torch_mlp" in lower:
        parts.append("MLP")
    elif "torch_board" in lower:
        parts.append("Board CNN")
    elif "constraint_graph" in lower or "train_graph" in lower:
        parts.append("Graph")

    date_match = re.search(r"(20\d{6})", lower)
    date_label = _format_compact_date(date_match.group(1)) if date_match else None
    if "production" in lower or "prod" in lower:
        parts.append(f"prod {date_label}" if date_label else "prod")
    elif "generated" in lower or "gen" in lower:
        parts.append(f"gen {date_label}" if date_label else "generated")
    elif date_label:
        parts.append(date_label)

    if not parts:
        parts.append(stem.replace("_", " ").replace("-", " ").title())
    return " · ".join(parts)


def _champion_model_label(path: str | Path, beam_width: Any = None) -> str:
    base = _model_display_label(path)
    beam = f"beam{beam_width}" if beam_width is not None else None
    return " · ".join(part for part in ("Champion", base, beam) if part)


def _format_compact_date(value: str) -> str:
    return f"{value[0:4]}-{value[4:6]}-{value[6:8]}"


def _new_job_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _public_job(job: JSON) -> JSON:
    public = {key: value for key, value in job.items() if key != "active_process"}
    return json.loads(json.dumps(public))


def _safe_stem(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned[:80] or "lab_job"


def _required_text(params: JSON, key: str) -> str:
    value = _optional_text(params, key)
    if not value:
        raise ValueError(f"{key} is required")
    return value


def _optional_text(params: JSON, key: str) -> str | None:
    value = params.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} must be text")
    value = str(value).strip()
    return value or None


def _positive_int(value: Any, name: str) -> int:
    integer = _parse_int(value, name)
    if integer < 1:
        raise ValueError(f"{name} must be at least 1")
    return integer


def _optional_positive_int(value: Any, name: str) -> int | None:
    if value in {None, ""}:
        return None
    return _positive_int(value, name)


def _positive_float(value: Any, name: str) -> float:
    number = _parse_float(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _nonnegative_float(value: Any, name: str) -> float:
    number = _parse_float(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _parse_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        else:
            try:
                if isinstance(value, str) and value.strip():
                    if any(ch in value.lower() for ch in (".", "e", "nan", "inf")):
                        raise ValueError
                    return int(value)
            except (TypeError, ValueError):
                raise ValueError(f"{name} must be an integer") from None
    try:
        return int(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{name} must be an integer") from None


def _parse_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off", ""}:
            return False
    raise ValueError(f"{name} must be true or false")



INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Wordoku Lab</title>
  <link rel="stylesheet" href="/styles.css">
</head>
<body>
  <a class="skip-link" href="#main">Skip to Lab</a>
  <div class="shell">
    <header class="topbar">
      <div class="brand-block">
        <h1>Wordoku Lab</h1>
      </div>
      <aside class="champion-strip" aria-live="polite">
        <span class="panel-label" id="champion-label">Solver result</span>
        <strong id="champion-rate">Loading</strong>
        <span id="champion-detail">Reading local experiments</span>
        <small id="champion-meta">No champion loaded yet.</small>
      </aside>
    </header>

    <nav class="tabs" aria-label="Lab sections">
      <button class="tab-button active" type="button" data-tab="replay">Search replay</button>
      <button class="tab-button" type="button" data-tab="arena">Arena</button>
      <button class="tab-button" type="button" data-tab="models">Models</button>
      <button class="tab-button" type="button" data-tab="experiments">Experiments</button>
      <button class="tab-button" type="button" data-tab="activity">Sweeps & jobs</button>
      <button class="secondary refresh" id="refresh-button" type="button">Refresh</button>
    </nav>

    <main id="main">
      <section class="tab-panel active" id="panel-replay" data-panel="replay">
        <iframe title="Step through the search" src="/replay/index.html"></iframe>
      </section>
      <section class="tab-panel" id="panel-arena" data-panel="arena" aria-labelledby="arena-title">
        <div class="arena-layout">
          <aside class="panel control-panel">
            <div class="section-head compact">
              <div>
                <h2 id="arena-title">Arena</h2>
              </div>
              <button class="secondary" id="arena-random" type="button">Random</button>
            </div>
            <form id="arena-form" class="lab-form">
              <label title="Which file of puzzles to pull from">Puzzle dataset<select name="raw_path" required><option value="">Loading datasets...</option></select></label>
              <div class="form-row two-tight">
                <label>Difficulty<select name="difficulty"><option value="">Any</option><option value="easy">Easy</option><option value="medium">Medium</option><option value="hard">Hard</option><option value="target-32">Target 32 clues</option><option value="target-27">Target 27 clues</option><option value="target-23">Target 23 clues</option></select></label>
                <label title="Filter to puzzles where the tracked models behave differently (based on validation results)">Puzzle set<select name="mode"><option value="all">All puzzles</option><option value="disagreements">Where the models disagree</option><option value="baseline_misses_helped">Selected model missed, other model solved</option><option value="none_solved">Solved by none</option></select></label>
                <label title="Fix the random pick so it's repeatable">Seed<input name="seed" type="number" step="1" placeholder="optional"></label>
              </div>
              <label>Puzzle<select name="puzzle_index" id="arena-puzzle-select" disabled><option value="">Choose a dataset first</option></select></label>
              <div class="model-pair">
                <label>Model A<select name="model_a_path" required></select></label>
                <label>Model B<select name="model_b_path" required></select></label>
              </div>
              <div class="form-row three">
                <label title="Greedy = always take the top guess. Beam = keep several candidate boards and explore them in parallel (more thorough).">Strategy<select name="strategy"><option value="greedy">Greedy</option><option value="beam" selected>Beam</option><option value="adaptive_beam">Adaptive (32, 64, 128)</option></select></label>
                <label title="How many candidate boards beam search keeps at once. Higher = more thorough but slower.">Beam width<input name="beam_width" type="number" min="1" max="64" value="8"></label>
                <label title="Safety cap on how many board states the search may explore before giving up.">Max nodes<input name="max_nodes" type="number" min="1" max="20000" value="500"></label>
              </div>
              <div class="form-row three">
                <label title="Higher temperature spreads out the model's guesses (more exploratory); lower makes it more confident in its top pick.">Temperature<input name="temperature" type="number" min="0.01" max="10" step="0.01" value="1.0"></label>
                <label title="Maximum number of cells to fill before stopping">Steps<input name="max_steps" type="number" min="1" max="200" value="81"></label>
                <label title="cpu, or cuda if a GPU is available">Device<input name="device" value="cpu"></label>
              </div>
              <div class="action-row">
                <button class="secondary" id="arena-load" type="button">Load puzzles</button>
                <button class="primary" type="submit">Run arena</button>
              </div>
              <p class="form-status" id="arena-status" role="status"></p>
              <div id="difference-summary" class="loading">Loading model differences...</div>
            </form>
          </aside>
          <section class="panel arena-main">
            <div id="arena-result" class="arena-empty">
              <strong>Select a puzzle and two models.</strong>
            </div>
          </section>
        </div>
      </section>

      <section class="tab-panel" id="panel-models" data-panel="models" aria-labelledby="models-title">
        <div class="overview-grid">
          <section class="panel overview-card" aria-labelledby="overview-title">
            <div class="section-head"><h2 id="overview-title">Local state</h2></div>
            <div class="metric-grid">
              <div><span>Models</span><strong id="model-count">-</strong></div>
              <div><span>Sweeps</span><strong id="sweep-count">-</strong></div>
              <div><span>Running jobs</span><strong id="job-count">-</strong></div>
            </div>
          </section>
          <section class="panel" aria-labelledby="models-title">
            <div class="section-head"><h2 id="models-title">Discovered models</h2></div>
            <div id="model-list" class="list loading">Loading models...</div>
          </section>
        </div>
      </section>

      <section class="tab-panel" id="panel-experiments" data-panel="experiments" aria-labelledby="experiments-title">
        <div class="two-column">
          <section class="panel form-card" aria-labelledby="h2h-title">
            <div class="section-head"><div><p class="eyebrow">Batch compare</p><h2 id="h2h-title">Same records, same budget</h2></div></div>
            <form id="h2h-form" class="lab-form">
              <label>Model A<select name="model_a_path" required></select></label>
              <label>Model B<select name="model_b_path" required></select></label>
              <label title="Puzzle file to compare against">Puzzle dataset<select name="raw_path" required><option value="">Loading datasets...</option></select></label>
              <label title="Optional JSONL of exact puzzle IDs to compare">Limit to these puzzles<input name="ids_from_examples" list="split-files" placeholder="data/processed/.../val.jsonl"></label>
              <div class="form-row two-tight"><label title="Beam width for comparison runs">Beam width<input name="beam_width" type="number" min="1" value="8"></label><label title="Maximum nodes allowed during search">Max nodes<input name="max_nodes" type="number" min="1" value="500"></label></div>
              <div class="form-row two-tight"><label title="Temperature for comparison runs">Temperature<input name="temperature" type="number" min="0.01" step="0.01" value="1.0"></label><label title="Maximum number of puzzles to compare">Limit<input name="limit" type="number" min="1" placeholder="optional"></label></div>
              <label title="Compute device to use">Device<input name="device" value="cpu"></label>
              <button class="primary" type="submit">Launch comparison</button>
              <p class="form-status" id="h2h-status" role="status"></p>
            </form>
          </section>
          <section class="panel form-card" aria-labelledby="train-title">
            <div class="section-head"><div><p class="eyebrow">Training</p><h2 id="train-title">Train a new model</h2></div></div>
            <form id="train-form" class="lab-form">
              <label title="Folder containing train/validation split files">Training-data folder<input name="splits_dir" list="split-dirs" placeholder="data/processed/..._splits" required></label>
              <div class="form-row two-tight"><label title="Number of training passes over the dataset">Epochs<input name="epochs" type="number" min="1" value="5"></label><label title="How many puzzles per update step">Batch size<input name="batch_size" type="number" min="1" value="256"></label></div>
              <div class="form-row two-tight"><label title="Step size for weight updates">Learning rate<input name="learning_rate" type="number" min="0.000001" step="0.000001" value="0.001"></label><label title="How much ranking loss to mix into checkpoint selection">Ranking weight<input name="ranking_weight" type="number" min="0" step="0.05" value="0.0"></label></div>
              <label title="Metric used to choose which checkpoint to keep">Checkpoint metric<select name="checkpoint_metric"><option value="val_accuracy">validation accuracy</option><option value="val_mrr">validation ranking (MRR)</option></select></label>
              <label title="Filename prefix for saved outputs">Output prefix<input name="output_prefix" value="lab_h256_candidate"></label>
              <label title="Compute device to use">Device<input name="device" value="cpu"></label>
              <button class="primary" type="submit">Launch training</button>
              <p class="form-status" id="train-status" role="status"></p>
            </form>
          </section>
        </div>
      </section>

      <section class="tab-panel" id="panel-activity" data-panel="activity" aria-label="Sweeps and jobs">
        <section class="panel" aria-label="Sweeps and jobs">
          <div class="two-column">
            <div><h3>Recent sweeps</h3><div id="sweep-list" class="list loading">Loading sweeps...</div></div>
            <div><h3>Jobs</h3><div id="job-list" class="list loading">No jobs yet.</div></div>
          </div>
        </section>
      </section>
    </main>
  </div>
  <datalist id="raw-paths"></datalist>
  <datalist id="split-dirs"></datalist>
  <datalist id="split-files"></datalist>
  <script>window.WORDOKU_LAB_TOKEN = "__WORDOKU_LAB_TOKEN__";</script>
  <script src="/app.js"></script>
</body>
</html>
"""


STYLES_CSS = """:root {
  color-scheme: light;
  --bg: #f6f4ee;
  --surface: #fffdf8;
  --surface-strong: #f8f3e8;
  --surface-ink: #25241f;
  --ink: #20201d;
  --muted: #6d685f;
  --soft: #8d8577;
  --line: #d8d0c2;
  --line-strong: #a99f91;
  --accent: #1a47a6;
  --accent-soft: #e6f0fc;
  --accent-ink: #ffffff;
  --bad: #a43333;
  --bad-soft: #f2dede;
  --warn: #a45b12;
  --focus: #1f6feb;
  --shadow: none;
  --radius: 8px;
  --radius-sm: 6px;
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
* { box-sizing: border-box; }
html,body {overflow-x:clip}
iframe {width:100%;border:0;display:block;height:1040px}
@media (max-width:660px) {iframe {height:1780px}}
body {
  margin: 0;
  min-height: 100dvh;
  background:var(--bg);
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}
button, select, input { font: inherit; }
button, select, input { border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
button { border-radius: var(--radius-sm); min-height: 34px; padding: 0 12px; font-weight: 600; cursor: pointer; transition: transform 140ms ease, border-color 140ms ease, background 140ms ease, box-shadow 140ms ease; }
button:hover, select:hover, input:hover { border-color: var(--accent); }
button:hover { background: var(--surface-strong); box-shadow: 0 2px 8px rgba(26, 71, 166, 0.12); }
button:active { transform: translateY(1px); }
button:focus-visible, select:focus-visible, input:focus-visible, .skip-link:focus-visible { outline: 3px solid color-mix(in srgb, var(--focus) 45%, transparent); outline-offset: 2px; }
.skip-link { position: fixed; left: 16px; top: 12px; z-index: 10; transform: translateY(-180%); background: var(--ink); color: var(--surface); padding: 8px 12px; border-radius: var(--radius-sm); }
.skip-link:focus { transform: translateY(0); }
#arena-form label[hidden] { display: none; }
.shell { width: min(1480px, calc(100% - 32px)); margin: 0 auto; padding: 22px 0 40px; }
.topbar { display: grid; grid-template-columns: minmax(0, 1fr) minmax(280px, 420px); gap: 18px; align-items: end; margin-bottom: 14px; }
.brand-block { min-width: 0; }
.eyebrow { margin: 0 0 4px; color: var(--accent); font-size: 11px; font-weight: 700;  text-transform: none; }
h1, h2, h3, p { margin-top: 0; }
h1 { margin-bottom: 6px; font-size: clamp(1.6rem, 2.4vw, 2rem); line-height: 1.04; letter-spacing: -0.02em; }
h2 { margin-bottom: 4px; font-size: clamp(1.05rem, 1.6vw, 1.45rem); line-height: 1.08; letter-spacing: -0.02em; }
h3 { margin-bottom: 10px; color: var(--muted); font-size: 0.78rem; text-transform: none;  }
.lede { max-width: 68ch; margin-bottom: 0; color: var(--muted); font-size: 0.98rem; line-height: 1.45; text-wrap: pretty; }
.champion-strip, .panel { border: 1px solid var(--line); border-radius: var(--radius); background: rgba(255, 253, 248, 0.94); box-shadow: var(--shadow); }
.champion-strip { display: grid; gap: 3px; padding: 12px 14px; }
.panel-label, .muted, .list small { color: var(--muted); }
.champion-strip strong { font: 700 2rem/1 ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--accent); letter-spacing: -0.05em; }
.champion-strip small { color: var(--soft); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tabs { position: sticky; top: 0; z-index: 5; display: flex; align-items: center; gap: 6px; margin-bottom: 14px; padding: 8px; border: 1px solid var(--line); border-radius: var(--radius); background:var(--bg);flex-wrap:wrap; }
.tab-button { background: transparent; color: var(--muted); border-color: transparent; }
.tab-button.active { background: var(--ink); color: var(--surface); border-color: var(--ink); }
.refresh { margin-left: auto; }
.primary { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }
.primary:hover { background: #15397f; }
.secondary { background: var(--surface); color: var(--ink); }
.tab-panel { display: none; }
.tab-panel.active { display: block; }
.arena-layout { display: grid; grid-template-columns: minmax(300px, 390px) minmax(0, 1fr); gap: 14px; align-items: start; }
.panel { padding: 14px; min-width: 0; }
.control-panel { position: sticky; top: 74px; }
.section-head { display: flex; align-items: start; justify-content: space-between; gap: 12px; margin-bottom: 12px; }
.section-head.compact { margin-bottom: 10px; }
.lab-form { display: flex; flex-direction: column; gap: 10px; }
.form-card { display: flex; flex-direction: column; }
.form-card .lab-form { flex: 1; }
.form-card .lab-form .primary { margin-top: auto; }
label { display: grid; gap: 5px; color: var(--muted); font-size: 12px; font-weight: 600; }
input, select { width: 100%; min-height: 34px; border-radius: var(--radius-sm); padding: 0 10px; outline: none; }
select { padding-right: 30px; }
input:focus, select:focus { border-color: var(--accent); box-shadow: 0 0 0 3px color-mix(in srgb, var(--accent) 18%, transparent); }
.form-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.form-row.two-tight { grid-template-columns: 1fr 1fr; }
.form-row.three { grid-template-columns: repeat(3, 1fr); }
.model-pair { display: grid; gap: 8px; padding: 10px; border: 1px solid var(--line); border-radius: var(--radius-sm); background: var(--surface-strong); }
.action-row, .arena-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.form-status { min-height: 1.2em; margin: 0; color: var(--accent); font-size: 12px; }
.arena-main { min-height: 680px; }
.arena-empty { display: grid; place-items: center; gap: 4px; min-height: 560px; border: 1px dashed var(--line-strong); border-radius: var(--radius); color: var(--muted); background: repeating-linear-gradient(135deg, rgba(26,71,166,0.04) 0 8px, transparent 8px 16px), var(--surface-strong); text-align: center; }
.arena-empty strong { color: var(--ink); font-size: 1.25rem; }
.arena-stage { display: grid; gap: 12px; }
.arena-toolbar { display: grid; grid-template-columns: 1fr auto; gap: 12px; align-items: center; border: 1px solid var(--line); border-radius: var(--radius); padding: 10px 12px; background: var(--surface-strong); }
.arena-toolbar .controls { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.arena-speed { display: flex; align-items: center; gap: 6px; color: var(--muted); font-size: 11px; }
.arena-speed input { width: 96px; accent-color: var(--accent); }
.diff-summary { margin-top: 4px; border: 1px solid var(--line); border-radius: var(--radius-sm); padding: 10px; background: var(--surface-strong); }
.diff-summary .eyebrow { margin-bottom: 6px; }
.arena-toolbar strong { font-size: 1rem; }
.arena-compare { display: grid; grid-template-columns: auto 1fr; gap: 10px; align-items: center; border: 1px solid var(--line); border-radius: var(--radius-sm); padding: 9px 11px; background: #fffaf1; color: var(--muted); font-size: 12px; }
.arena-compare strong { color: var(--ink); font-size: 0.9rem; }
.arena-branch { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-top: 12px; }
.branch-card { border: 1px solid var(--line); border-radius: var(--radius-sm); padding: 10px 11px; background: var(--surface); display: grid; gap: 8px; }
.branch-card header { display: flex; justify-content: space-between; gap: 10px; align-items: center; }
.branch-card strong { font-size: 0.95rem; }
.branch-list { display: grid; gap: 6px; max-height: 22rem; overflow-y: auto; }
.branch-card details { padding: 8px 0; }
.branch-card summary { cursor: pointer; }
.branch-row { font: 11px/1.35 ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--muted); }
.arena-boards { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.run-panel { overflow: hidden; border: 1px solid var(--line); border-radius: var(--radius); background: var(--surface); }
.run-panel header { display: grid; grid-template-columns: 1fr auto; gap: 10px; align-items: start; padding: 12px; border-bottom: 1px solid var(--line); background: var(--surface-strong); }
.run-panel h3 { margin: 0; color: var(--ink); text-transform: none; letter-spacing: -0.02em; font-size: 1.05rem; }
.board { display: grid; grid-template-columns: repeat(9, minmax(22px, 1fr)); margin: 12px; border: 3px solid var(--surface-ink); background: var(--surface-ink); gap: 1px; }
.cell { position: relative; aspect-ratio: 1; display: grid; place-items: center; background: #fffdf8; color: #958a7a; font: 800 clamp(0.78rem, 1.9vw, 1.15rem)/1 ui-monospace, SFMono-Regular, Menlo, monospace; }
.cell.given { color: var(--ink); }
.cell.filled { color: var(--accent); }
.cell.changed { background: var(--accent-soft); color: var(--accent); box-shadow: inset 0 0 0 2px var(--accent); }
.cell.diverge::after { content: ""; position: absolute; inset: 2px; border: 2px dashed color-mix(in srgb, var(--warn) 70%, transparent); border-radius: 4px; pointer-events: none; }
.cell:nth-child(3n) { border-right: 2px solid var(--surface-ink); }
.cell:nth-child(9n) { border-right: 0; }
.cell:nth-child(n+19):nth-child(-n+27), .cell:nth-child(n+46):nth-child(-n+54) { border-bottom: 2px solid var(--surface-ink); }
.rankings { display: grid; gap: 6px; padding: 0 12px 12px; }
.ranking-row { display: grid; grid-template-columns: 34px 1fr 52px; gap: 8px; align-items: center; color: var(--muted); font: 12px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace; }
.bar { height: 7px; border-radius: 999px; background: #ebe2d3; overflow: hidden; }
.bar span { display: block; height: 100%; background: var(--accent); }
.metric-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }
.metric-grid div { padding: 10px; border: 1px solid var(--line); border-radius: var(--radius-sm); background: var(--surface-strong); }
.metric-grid span { display: block; color: var(--muted); font-size: 12px; }
.metric-grid strong { display: block; margin-top: 6px; font: 700 1.55rem/1 ui-monospace, SFMono-Regular, Menlo, monospace; }
.overview-grid { display: grid; grid-template-columns: 320px minmax(0, 1fr); gap: 14px; align-items: start; }
.two-column { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.list { display: grid; gap: 8px; }
.row, .model-card { border: 1px solid var(--line); border-radius: var(--radius-sm); padding: 10px; background: var(--surface); }
.model-card > summary { display: flex; align-items: center; gap: 10px; cursor: pointer; list-style: none; }
.model-card > summary::-webkit-details-marker { display: none; }
.model-card > summary strong { flex: 1; overflow-wrap: anywhere; }
.model-card > summary::after { content: "›"; color: var(--muted); font-size: 1.15rem; line-height: 1; transition: transform 140ms ease; }
.model-card[open] > summary::after { transform: rotate(90deg); }
.model-card[open] > summary { margin-bottom: 4px; }
.row.current { border-color: var(--accent); background: var(--accent-soft); }
.row-head, .model-head { display: flex; justify-content: space-between; gap: 12px; align-items: baseline; }
.row strong, .model-head strong { overflow-wrap: anywhere; }
.tag { display: inline-flex; align-items: center; min-height: 24px; border: 1px solid var(--line); border-radius: 999px; padding: 0 8px; color: var(--accent); background: var(--accent-soft); font: 700 11px/1 ui-monospace, SFMono-Regular, Menlo, monospace; white-space: nowrap; }
.meta { display: flex; flex-wrap: wrap; gap: 5px 12px; margin-top: 8px; color: var(--muted); font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; }
.path { display: block; margin-top: 8px; color: var(--soft); font: 11px/1.35 ui-monospace, SFMono-Regular, Menlo, monospace; overflow-wrap: anywhere; }
.loading { color: var(--muted); border: 1px dashed var(--line-strong); border-radius: var(--radius-sm); padding: 14px; background: var(--surface-strong); }
.error { color: var(--bad); }
@media (max-width: 1100px) {
  .topbar, .arena-layout, .overview-grid, .two-column, .arena-boards { grid-template-columns: 1fr; }
  .control-panel { position: static; }
  .arena-main { min-height: auto; }
  .arena-empty { min-height: 320px; }
}
@media (max-width: 680px) {
  #arena-form label[hidden] { display: none; }
.shell { width: min(100% - 20px, 1480px); padding-top: 14px; }
  .tabs { overflow-x: auto; align-items: stretch; }
  .refresh { margin-left: 0; }
  .metric-grid, .form-row, .form-row.two-tight, .form-row.three { grid-template-columns: 1fr; }
  .arena-toolbar { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: no-preference) {
  .tab-panel.active { animation: rise 220ms ease both; }
  @keyframes rise { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
}
"""


APP_JS = """const state = { models: [], paths: { raw_paths: [], split_dirs: [] }, differences: null, lastJobId: null, arena: { payload: null, step: 0, playing: false, timer: null, speed: 700, puzzles: [], puzzleKey: null, loadingPuzzles: false } };
const $ = (id) => document.getElementById(id);
const fmtPct = (value) => value == null ? "-" : `${(value * 100).toFixed(1)}%`;
const esc = (value) => String(value ?? "").replace(/[&<>'"]/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));
const modelByPath = (path) => state.models.find((m) => m.model_path === path);

async function api(path, options) {
  options = options || {};
  options.headers = Object.assign({}, options.headers || {}, { 'X-Wordoku-Lab-Token': window.WORDOKU_LAB_TOKEN || '' });
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed: ${res.status}`);
  return data;
}

async function refreshAll() {
  try {
    const [overview, models, sweeps, jobs, paths, differences] = await Promise.all([
      api('/api/overview'), api('/api/models'), api('/api/sweeps'), api('/api/jobs'), api('/api/paths'), api('/api/differences')
    ]);
    state.models = models.models;
    state.paths = paths;
    state.differences = differences;
    renderOverview(overview);
    renderModels(models.models);
    renderSweeps(sweeps.sweeps);
    renderJobs(jobs.jobs);
    hydrateForms();
    renderDifferenceSummary();
    if (document.querySelector('[data-panel="arena"].active')) maybeAutoLoadArenaPuzzles();
  } catch (err) {
    $('model-list').innerHTML = `<div class="error">${esc(err.message)}</div>`;
  }
}

function renderOverview(data) {
  $('model-count').textContent = data.model_count;
  $('sweep-count').textContent = data.sweep_count;
  $('job-count').textContent = data.running_jobs;
  const champ = data.champion;
  $('champion-label').textContent = champ ? champ.result_label : 'Solver result';
  if (!champ) {
    $('champion-rate').textContent = 'None';
    $('champion-detail').textContent = 'No champion JSON found';
    $('champion-meta').textContent = 'Record a champion to pin a baseline for comparisons.';
    return;
  }
  $('champion-rate').textContent = fmtPct(champ.solve_rate);
  $('champion-detail').textContent = `${champ.solved_count}/${champ.record_count} solved`;
  const legacy = champ.checkpoint_provenance === 'legacy_unhashed' ? ' · Legacy checkpoint without a training input hash' : '';
  $('champion-meta').textContent = `${champ.model_label || champ.model_path} · ${champ.solver_summary || 'strategy'}${legacy}`;
}

function renderModels(models) {
  if (!models.length) { $('model-list').innerHTML = '<div class="loading">No models discovered yet.</div>'; return; }
  $('model-list').innerHTML = models.map((m) => `<details class="model-card">
    <summary title="${esc(decodeModelTitle(m.label))}"><strong>${esc(m.label)}</strong>${tagHtml(modelStatus(m), modelStatus(m))}</summary>
    <div class="meta">
      <span title="How often it predicts the right letter for a single cell, on the validation split">validation accuracy ${fmtPct(m.best_val_accuracy)}</span>
      <span title="Historical run log">${m.test_accuracy == null ? "" : "Retrospective test accuracy " + fmtPct(m.test_accuracy)}</span>
      <span title="Number of training passes over the data">${m.completed_epochs || '-'} epochs</span>
    </div>
    <code class="path">${esc(m.model_path)}</code>
  </details>`).join('');
}

function modelStatus(m) {
  if (m.champion_solve_rate != null || m.status === 'champion') return 'archived champion';
  if (m.duplicate_level === 'near_duplicate') return 'near-dup';
  if (m.status) return m.status;
  if (m.model_exists) return 'checkpoint';
  return 'model';
}

function tagTitle(status) {
  const mapping = {
    'near-dup': '≈ champion (barely differs)',
    checkpoint: 'saved training checkpoint',
    complete: 'completed model',
    model: 'model artifact',
  };
  const text = String(status || '');
  const beam = text.match(/^beam(\\d+)$/i);
  if (beam) return `beam width ${beam[1]}`;
  const adaptive = text.match(/^adaptive-(.+)$/i);
  if (adaptive) {
    const attempts = [...text.matchAll(/-([0-9]+)-cap([0-9]+)(?:-([0-9.e+-]+)s)?/gi)];
    if (!attempts.length) return `adaptive beam ${adaptive[1].split('-').join('→')}`;
    const steps = attempts.map(([, width, nodes, seconds]) =>
      `${width} (${nodes} nodes${seconds ? `, ${seconds} s` : ''})`);
    return `adaptive beam ${steps.join(' → ')}`;
  }
  return mapping[status] || status || '';
}

function tagHtml(label, status) {
  return `<span class="tag" title="${esc(tagTitle(status))}">${esc(label)}</span>`;
}

function decodeModelTitle(label) {
  const tokens = String(label || '').replace(/[_/]+/g, ' ').replace(/\\s+/g, ' ').trim().split(' ').filter(Boolean);
  return tokens.map((token) => {
    if (/^(Failure-aug|failure|augmented)$/i.test(token)) return 'failure-augmented';
    if (/^h256$/i.test(token)) return '256 hidden units';
    const rank = token.match(/^rank(\\d*\\.?\\d+)$/i);
    if (rank) {
      const raw = rank[1];
      const value = raw.includes('.') ? raw : `0.${raw.replace(/^0+/, '') || '0'}`;
      return `ranking weight ${value}`;
    }
    if (/^(prod|gen)$/i.test(token)) return token.toLowerCase() === 'prod' ? 'production' : 'generator';
    if (/^(MLP|CNN|Graph|Transformer)$/i.test(token)) return 'architecture';
    if (/^\\d{4}(-\\d{2}){1,2}$/.test(token) || /^\\d{8}$/.test(token)) return 'date';
    return token;
  }).join(' ');
}

function modelOptionText(m) {
  const bits = [m.label];
  const diff = state.differences && (state.differences.challengers || []).find((row) => row.model_path === m.model_path);
  if (diff) bits.push(diff.duplicate_level === 'near_duplicate' ? 'near-dup' : `+${diff.helps_baseline_count}/-${diff.hurts_baseline_count}`);
  if (m.champion_solve_rate != null) bits.push(`solve ${fmtPct(m.champion_solve_rate)}`);
  else if (m.best_val_mrr != null) bits.push(`mrr ${Number(m.best_val_mrr).toFixed(3)}`);
  else if (m.best_val_accuracy != null) bits.push(`val ${fmtPct(m.best_val_accuracy)}`);
  if (m.status && m.status !== 'complete') bits.push(m.status);
  return bits.join(' · ');
}

function renderSweeps(sweeps) {
  if (!sweeps.length) { $('sweep-list').innerHTML = '<div class="loading">No solve sweeps found.</div>'; return; }
  $('sweep-list').innerHTML = sweeps.slice(0, 8).map((s) => {
    const b = s.best_result || {};
    return `<article class="row"><div class="row-head"><strong>${esc(s.label)}</strong>${tagHtml(b.name || 'n/a', b.name || 'n/a')}</div>
      <small>${esc(s.model_path)}</small><div class="meta"><span>solve ${fmtPct(b.solve_rate)}</span><span>${b.solved_count ?? '-'}/${b.record_count ?? s.record_count ?? '-'}</span><span>temperature ${s.temperature ?? '-'}</span><span>${esc(s.source_path)}</span></div></article>`;
  }).join('');
}

function renderJobs(jobs) {
  if (!jobs.length) { $('job-list').innerHTML = '<div class="loading">No jobs launched from this server yet.</div>'; return; }
  $('job-list').innerHTML = jobs.map((j) => {
    const stepText = j.status === 'complete' ? `${j.completed_steps || 0}/${(j.commands || []).length || 0} steps complete` : esc(j.current_step || 'waiting');
    const outputs = (j.commands || []).filter((c) => c.output_path).map((c) => c.output_path).slice(0, 2).join(' · ');
    const current = j.id === state.lastJobId ? ' current' : '';
    return `<article class="row${current}"><div class="row-head"><strong>${esc(j.kind)}</strong>${tagHtml(j.status, j.status)}</div>
      <small>${esc(j.id)}</small><div class="meta"><span>${stepText}</span><span>${esc(j.created_at)}</span><span>${j.error ? esc(j.error) : esc(outputs)}</span></div></article>`;
  }).join('');
}

function hydrateForms() {
  const options = state.models.filter(m => m.model_exists).map((m) => `<option value="${esc(m.model_path)}" title="${esc(m.model_path)}">${esc(modelOptionText(m))}</option>`).join('');
  document.querySelectorAll('select[name="model_a_path"], select[name="model_b_path"]').forEach((el) => {
    const current = el.value;
    el.innerHTML = options;
    if (current) el.value = current;
    else if (el.name === 'model_a_path' && state.differences?.baseline?.model_path) el.value = state.differences.baseline.model_path;
    else if (el.name === 'model_b_path' && modelByPath(state.differences?.challengers?.[0]?.model_path)?.model_exists) el.value = state.differences.challengers[0].model_path;
    else if (el.name === 'model_b_path' && el.options.length > 1) el.selectedIndex = 1;
  });
  const rawOptions = `<option value="">Choose dataset</option>` + state.paths.raw_paths.map((p) => `<option value="${esc(p)}">${esc(p)}</option>`).join('');
  document.querySelectorAll('select[name="raw_path"]').forEach((raw) => {
    const current = raw.value;
    raw.innerHTML = rawOptions;
    if (current) raw.value = current;
    else if (state.paths.raw_paths.length) raw.value = state.paths.raw_paths[state.paths.raw_paths.length - 1];
  });
  $('raw-paths').innerHTML = state.paths.raw_paths.map((p) => `<option value="${esc(p)}"></option>`).join('');
  $('split-dirs').innerHTML = state.paths.split_dirs.map((p) => `<option value="${esc(p)}"></option>`).join('');
  $('split-files').innerHTML = state.paths.split_dirs.map((p) => `${p}/val.jsonl`).map((p) => `<option value="${esc(p)}"></option>`).join('');
  syncArenaSettings();
  const split = document.querySelector('input[name="splits_dir"]');
  if (!split.value && state.paths.split_dirs.length) split.value = state.paths.split_dirs[state.paths.split_dirs.length - 1];
}

function syncArenaSettings() {
  const fields = $('arena-form').elements;
  const diff = state.differences;
  const filtered = fields.mode.value !== 'all' && diff?.validation_path;
  if (filtered) {
    fields.raw_path.value = diff.validation_path;
    fields.model_a_path.value = diff.baseline.model_path;
    fields.model_b_path.value = diff.challengers[0].model_path;
    fields.strategy.value = 'adaptive_beam';
  }
  for (const key of ['raw_path', 'model_a_path', 'model_b_path', 'strategy']) {
    fields[key].disabled = Boolean(filtered);
  }
  const adaptive = fields.strategy.value === 'adaptive_beam';
  for (const key of ['beam_width','max_nodes','temperature','max_steps','device']) {
    fields[key].closest('label').hidden = adaptive;
    fields[key].disabled = adaptive;
  }
}

function arenaPuzzleKey(data) {
  return `${data.raw_path || ''}|${data.difficulty || ''}|${data.mode || ''}`;
}

function maybeAutoLoadArenaPuzzles() {
  const form = $('arena-form');
  if (!form || state.arena.loadingPuzzles) return;
  const data = formData(form);
  const key = arenaPuzzleKey(data);
  if (data.raw_path && state.arena.puzzleKey !== key) loadArenaPuzzles();
}

function formData(form) {
  const data = Object.fromEntries(new FormData(form).entries());
  if (form.id === 'arena-form' && data.mode !== 'all') {
    for (const key of ['raw_path', 'model_a_path', 'model_b_path', 'strategy']) {
      data[key] = form.elements[key].value;
    }
  }
  return data;
}

async function submitForm(formId, endpoint, statusId) {
  const status = $(statusId);
  status.textContent = 'Launching...';
  try {
    const data = await api(endpoint, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(formData($(formId))) });
    state.lastJobId = data.job.id;
    status.textContent = `Queued ${data.job.kind}; tracking in Sweeps & jobs.`;
    await refreshAll();
    setActiveTab('activity');
    $('job-list').scrollIntoView({ block: 'nearest' });
  } catch (err) {
    status.innerHTML = `<span class="error">${esc(err.message)}</span>`;
  }
}

async function loadArenaPuzzles({ randomize = false } = {}) {
  const form = $('arena-form');
  const status = $('arena-status');
  const data = formData(form);
  const select = $('arena-puzzle-select');
  const key = arenaPuzzleKey(data);
  if (!data.raw_path) {
    select.disabled = true;
    select.innerHTML = '<option value="">Choose a dataset first</option>';
    status.textContent = 'Choose a raw dataset first.';
    return;
  }
  state.arena.loadingPuzzles = true;
  status.textContent = 'Loading puzzle choices...';
  select.disabled = true;
  select.innerHTML = '<option value="">Loading puzzles...</option>';
  try {
    const qs = new URLSearchParams({ raw_path: data.raw_path || '', limit: '120', mode: data.mode || 'all' });
    if (data.difficulty) qs.set('difficulty', data.difficulty);
    const result = await api(`/api/arena/puzzles?${qs.toString()}`);
    if (key !== arenaPuzzleKey(formData(form))) return;
    state.arena.puzzles = result.puzzles;
    state.arena.puzzleKey = key;
    select.disabled = !result.puzzles.length;
    select.innerHTML = result.puzzles.length
      ? result.puzzles.map((p) => `<option value="${p.source_index}">${esc(p.id)} · ${esc(p.display_word || p.word || 'WORDOKU')} · ${esc(p.difficulty)} · ${p.blank_count} blanks</option>`).join('')
      : '<option value="">No matching puzzles</option>';
    if (result.puzzles.length && randomize && data.mode !== 'all') {
      const index = data.seed === '' ? Math.floor(Math.random() * result.puzzles.length) : Math.abs(Number(data.seed)) % result.puzzles.length;
      select.selectedIndex = index;
    }
    status.textContent = result.puzzles.length ? `${result.puzzles.length} puzzles loaded` : 'No matching puzzles found';
  } catch (err) {
    status.innerHTML = `<span class="error">${esc(err.message)}</span>`;
  } finally {
    state.arena.loadingPuzzles = false;
  }
}

async function submitArena(randomize = false) {
  const status = $('arena-status');
  const data = formData($('arena-form'));
  if (!data.puzzle_index || arenaPuzzleKey(data) !== state.arena.puzzleKey) {
    status.textContent = 'Choose a matching puzzle to compare.';
    return;
  }
  if (randomize && data.mode === 'all') { data.random = true; delete data.puzzle_index; }
  status.textContent = 'Tracing both models...';
  try {
    const result = await api('/api/arena/compare', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
    state.arena.payload = result.arena;
    const index = result.arena.puzzle.source_index;
    const selected = $('arena-puzzle-select');
    if (![...selected.options].some(option => Number(option.value) === index)) {
      selected.add(new Option(result.arena.puzzle.id, index));
    }
    selected.value = String(index);
    state.arena.step = 0;
    stopArenaPlayback();
    status.textContent = result.arena.source_warning || 'Arena trace ready';
    renderArena();
  } catch (err) {
    status.innerHTML = `<span class="error">${esc(err.message)}</span>`;
  }
}

function renderArena() {
  const payload = state.arena.payload;
  if (!payload) return;
  const maxStep = Math.max(...payload.runs.map((r) => (r.trace.events || []).length), 0);
  const puzzle = payload.puzzle;
  const speedValue = 120 + 1200 - state.arena.speed;
  $('arena-result').className = 'arena-stage';
  $('arena-result').innerHTML = `<div class="arena-toolbar">
    <div><strong>${esc(puzzle.id)}</strong><div class="meta"><span>${esc(puzzle.display_word || puzzle.word || 'WORDOKU')}</span><span>${esc(puzzle.difficulty)}</span><span>${puzzle.blank_count} blanks</span><span id="arena-step"></span><span id="arena-differences"></span></div></div>
    <div class="controls"><button class="secondary" type="button" data-arena="reset">Reset</button><button class="secondary" type="button" data-arena="prev">Back</button><button class="primary" type="button" data-arena="play">Play</button><button class="secondary" type="button" data-arena="next">Next</button><button class="secondary" type="button" data-arena="end">End</button><label class="arena-speed"><span>Speed</span><input type="range" min="120" max="1200" step="40" value="${speedValue}" data-arena-speed aria-label="Playback speed"></label></div>
  </div>${comparisonHtml(payload)}<div class="arena-boards" id="arena-boards"></div>`;
  $('arena-result').querySelectorAll('button[data-arena]').forEach((button) => button.addEventListener('click', () => arenaAction(button.dataset.arena, maxStep)));
  const speedEl = $('arena-result').querySelector('[data-arena-speed]');
  if (speedEl) speedEl.addEventListener('input', () => { state.arena.speed = Number(speedEl.min) + Number(speedEl.max) - Number(speedEl.value); if (state.arena.playing) restartArenaTimer(); });
  renderArenaStep();
}

function renderArenaStep() {
  const { payload, step, playing } = state.arena;
  const maxStep = Math.max(...payload.runs.map((r) => (r.trace.events || []).length), 0);
  const diverge = divergenceSet(payload, step);
  $('arena-step').textContent = `step ${step}/${maxStep}`;
  $('arena-differences').textContent = diverge.size ? `${diverge.size} cells differ` : '';
  $('arena-result').querySelector('[data-arena="play"]').textContent = playing ? 'Pause' : 'Play';
  $('arena-boards').innerHTML = payload.runs.map((run) => runPanelHtml(run, step, diverge)).join('');
}

function boardAtStep(run, step) {
  const events = run.trace.events || [];
  if (step <= 0) return run.trace.puzzle.initial_board || [];
  const idx = Math.min(step, events.length) - 1;
  if (idx >= 0 && events[idx]) return events[idx].board_after;
  return (run.trace.summary && run.trace.summary.final_board) || run.trace.puzzle.initial_board || [];
}

function divergenceSet(payload, step) {
  const set = new Set();
  if (!payload.runs || payload.runs.length < 2) return set;
  const a = boardAtStep(payload.runs[0], step);
  const b = boardAtStep(payload.runs[1], step);
  const givens = (payload.puzzle && payload.puzzle.givens_mask) || [];
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i += 1) { if (!givens[i] && a[i] !== b[i]) set.add(i); }
  return set;
}

function comparisonHtml(payload) {
  if (!payload || !payload.runs || payload.runs.length < 2) return '';
  const a = runStats(payload.runs[0]);
  const b = runStats(payload.runs[1]);
  const divergence = firstDivergence(payload.runs[0], payload.runs[1]);
  const sameBoard = finalBoardDiff(a.finalBoard, b.finalBoard) === 0;
  let verdict = 'Different solving path';
  if (a.solved !== b.solved) verdict = a.solved ? `${payload.runs[0].model.label} solved` : `${payload.runs[1].model.label} solved`;
  else if (a.remaining !== b.remaining) verdict = a.remaining < b.remaining ? `${payload.runs[0].model.label} closer` : `${payload.runs[1].model.label} closer`;
  else if (a.filled !== b.filled) verdict = a.filled > b.filled ? `${payload.runs[0].model.label} filled more` : `${payload.runs[1].model.label} filled more`;
  else if (sameBoard) verdict = 'Same visible result';
  const detail = `${a.remaining} left vs ${b.remaining} left · ${a.calls} calls vs ${b.calls} calls · ${a.nodes} nodes vs ${b.nodes} nodes`;
  return `<div class="arena-compare"><strong>${esc(verdict)}</strong><span>${esc(detail)}</span><span>${esc(divergence)}</span></div>${branchInsightHtml(payload)}`;
}

function renderDifferenceSummary() {
  const panel = $('difference-summary');
  const diff = state.differences;
  if (!panel || !diff) return;
  const baseline = diff.baseline || {};
  const challenger = (diff.challengers || [])[0] || {};
  panel.className = 'diff-summary';
  const challengerBits = challenger.label
    ? `<span>Comparison: ${esc(challenger.label)}</span><span>+${challenger.helps_baseline_count ?? 0} it adds</span><span>−${challenger.hurts_baseline_count ?? 0} it loses</span><span>+${diff.union_gain_over_baseline ?? 0} combined</span>`
    : '<span>no challengers found</span>';
  panel.innerHTML = `<p class="eyebrow">Adaptive search on validation</p><strong>${esc(baseline.label || 'Baseline')}</strong><div class="meta"><span>${baseline.solve_count ?? 0}/${baseline.record_count ?? 0} solved</span>${challengerBits}</div>`;
}

function runStats(run) {
  const summary = run.trace.summary || {};
  const events = run.trace.events || [];
  const finalBoard = summary.final_board || (events.length ? events[events.length - 1].board_after : run.trace.puzzle.initial_board) || [];
  return {
    solved: !!summary.solved,
    status: summary.status || 'ready',
    filled: summary.filled_count ?? events.length,
    calls: summary.model_calls ?? 0,
    nodes: summary.nodes_expanded ?? 0,
    remaining: remainingBlanks(finalBoard),
    finalBoard,
    searchEvents: run.trace.search_events || [],
  };
}

function firstDivergence(runA, runB) {
  const eventsA = (runA.trace.events || []);
  const eventsB = (runB.trace.events || []);
  const length = Math.min(eventsA.length, eventsB.length);
  for (let i = 0; i < length; i += 1) {
    const a = eventsA[i];
    const b = eventsB[i];
    const keyA = `${a.cell_index}:${a.chosen?.letter || a.chosen?.value}`;
    const keyB = `${b.cell_index}:${b.chosen?.letter || b.chosen?.value}`;
    if (keyA !== keyB) return `First difference: step ${i + 1}, ${runA.model.label} chose ${a.chosen?.letter || a.chosen?.value}, ${runB.model.label} chose ${b.chosen?.letter || b.chosen?.value}`;
  }
  if (eventsA.length !== eventsB.length) return `First difference: path length ${eventsA.length} vs ${eventsB.length}`;
  return 'No path divergence in captured final path.';
}

function branchInsightHtml(payload) {
  return `<details class="search-details"><summary>Search details</summary><div class="arena-branch">${payload.runs.map((run) => branchCardHtml(run)).join('')}</div></details>`;
}

function branchCardHtml(run) {
  const summary = run.trace.summary || {};
  const searchEvents = run.trace.search_events || [];
  const attempts = summary.adaptive_attempts || [summary];
  const sections = attempts.map((attempt, index) => {
    const events = searchEvents.filter(event => event.attempt === index + 1);
    const width = attempt.beam_width ? ` · Beam ${attempt.beam_width}` : '';
    const rows = events.map((event, i) => {
      const gap = i ? event.sequence - events[i - 1].sequence - 1 : 0;
      const skipped = gap ? `<small>${gap} events omitted</small>` : '';
      const choices = event.top_candidates.map(cand =>
        `${esc(cand.letter)} ${(cand.probability * 100).toFixed(1)}%`).join(' · ');
      const action = event.type === 'prune' ? 'Dead end' : choices;
      return `${skipped}<div class="branch-row">#${event.sequence} · R${event.row + 1} C${event.col + 1} · ${action}</div>`;
    }).join('');
    const outcome = attempt.status === 'solved' ? 'Solved' : 'Unsolved';
    return `<details><summary>Attempt ${index + 1}${width} · ${outcome} · ${attempt.nodes_expanded} expansions</summary>
      <div class="branch-list">${rows}</div></details>`;
  }).join('');
  return `<article class="branch-card"><header><strong>${esc(run.model.label)}</strong></header>
    <div class="meta"><span>${summary.model_calls} calls</span><span>${summary.nodes_expanded} expansions</span></div>${sections}</article>`;
}

function remainingBlanks(board) {
  return (board || []).filter((value) => value === -1 || value == null).length;
}

function finalBoardDiff(a, b) {
  const length = Math.max((a || []).length, (b || []).length);
  let diff = 0;
  for (let i = 0; i < length; i += 1) if ((a || [])[i] !== (b || [])[i]) diff += 1;
  return diff;
}

function arenaAction(action, maxStep) {
  if (action === 'play') { toggleArenaPlayback(); return; }
  if (action === 'reset') setArenaStep(0);
  if (action === 'prev') setArenaStep(state.arena.step - 1);
  if (action === 'next') setArenaStep(state.arena.step + 1);
  if (action === 'end') setArenaStep(maxStep);
}

function setArenaStep(step) {
  const payload = state.arena.payload;
  if (!payload) return;
  const maxStep = Math.max(...payload.runs.map((r) => (r.trace.events || []).length), 0);
  state.arena.step = Math.max(0, Math.min(step, maxStep));
  renderArenaStep();
}

function toggleArenaPlayback() {
  if (state.arena.playing) { stopArenaPlayback(); renderArenaStep(); return; }
  state.arena.playing = true;
  renderArenaStep();
  startArenaTimer();
}

function startArenaTimer() {
  state.arena.timer = setInterval(() => {
    const payload = state.arena.payload;
    const maxStep = Math.max(...payload.runs.map((r) => (r.trace.events || []).length), 0);
    if (state.arena.step >= maxStep) { stopArenaPlayback(); renderArenaStep(); return; }
    state.arena.step += 1;
    renderArenaStep();
  }, state.arena.speed);
}

function restartArenaTimer() {
  if (state.arena.timer) clearInterval(state.arena.timer);
  startArenaTimer();
}

function stopArenaPlayback() {
  state.arena.playing = false;
  if (state.arena.timer) clearInterval(state.arena.timer);
  state.arena.timer = null;
}

function runPanelHtml(run, step, diverge) {
  const trace = run.trace;
  const events = trace.events || [];
  const eventIndex = Math.min(Math.max(step, 1), events.length) - 1;
  const event = step > 0 && eventIndex >= 0 ? events[eventIndex] : null;
  const board = event ? event.board_after : trace.puzzle.initial_board;
  const summary = trace.summary || {};
  const stats = runStats(run);
  return `<section class="run-panel"><header><h3>${esc(run.model.label)}</h3>${tagHtml(summary.status || 'ready', summary.status || 'ready')}</header>
    ${boardHtml(board, trace.puzzle, event, diverge)}
    <div class="meta"><span>${summary.solved ? 'solved' : `${stats.remaining} left`}</span><span>${stats.calls} calls</span><span>${stats.nodes} nodes</span><span>${events.length} steps</span></div>
    ${rankingsHtml(event)}
  </section>`;
}

function boardHtml(board, puzzle, event, diverge) {
  const alphabet = puzzle.alphabet || [];
  const givens = puzzle.givens_mask || [];
  const changed = event ? event.cell_index : -1;
  return `<div class="board" role="grid" aria-label="Wordoku board">${board.map((value, index) => {
    const cls = ['cell'];
    if (givens[index]) cls.push('given');
    if (value !== -1 && !givens[index]) cls.push('filled');
    if (diverge && diverge.has(index)) cls.push('diverge');
    if (index === changed) cls.push('changed');
    return `<div class="${cls.join(' ')}">${value === -1 || value == null ? '' : esc(alphabet[value] || String(value + 1))}</div>`;
  }).join('')}</div>`;
}

function rankingsHtml(event) {
  if (!event || !event.rankings || !event.rankings.length) return '<div class="rankings"><small class="muted">No ranking for this step.</small></div>';
  return `<div class="rankings">${event.rankings.slice(0, 5).map((r) => `<div class="ranking-row"><span>${esc(r.letter)}${r.is_correct ? '*' : ''}</span><div class="bar"><span style="width:${Math.max(2, Math.min(100, (r.probability || 0) * 100))}%"></span></div><span>${((r.probability || 0) * 100).toFixed(1)}%</span></div>`).join('')}</div>`;
}

function setActiveTab(name) {
  if (name === "arena") maybeAutoLoadArenaPuzzles();
  if (state.arena.playing) toggleArenaPlayback();
  document.querySelectorAll('[data-tab]').forEach((button) => button.classList.toggle('active', button.dataset.tab === name));
  document.querySelectorAll('[data-panel]').forEach((panel) => panel.classList.toggle('active', panel.dataset.panel === name));
}

document.querySelectorAll('[data-tab]').forEach((button) => button.addEventListener('click', () => setActiveTab(button.dataset.tab)));
$('refresh-button').addEventListener('click', refreshAll);
$('h2h-form').addEventListener('submit', (e) => { e.preventDefault(); submitForm('h2h-form', '/api/head-to-head', 'h2h-status'); });
$('train-form').addEventListener('submit', (e) => { e.preventDefault(); submitForm('train-form', '/api/train', 'train-status'); });
$('arena-load').addEventListener('click', () => loadArenaPuzzles());
$('arena-random').addEventListener('click', async () => { await loadArenaPuzzles({ randomize: true }); submitArena(true); });
$('arena-form').addEventListener('submit', (e) => { e.preventDefault(); submitArena(false); });
$('arena-form').querySelector('select[name="raw_path"]').addEventListener('change', () => loadArenaPuzzles());
$('arena-form').querySelector('select[name="difficulty"]').addEventListener('change', () => loadArenaPuzzles());
$('arena-form').elements.strategy.addEventListener('change', syncArenaSettings);
$('arena-form').elements.mode.addEventListener('change', () => {
  $('arena-form').elements.difficulty.value = '';
  syncArenaSettings();
  loadArenaPuzzles();
});
refreshAll();
setInterval(() => { if (document.querySelector('[data-panel="activity"].active')) refreshAll(); }, 3500);
"""


if __name__ == "__main__":
    raise SystemExit(main())
