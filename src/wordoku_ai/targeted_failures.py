"""Leakage-safe targeted failure mining for train-only workflow."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

from wordoku_ai.data import load_jsonl
from wordoku_ai.mine_failures import mine_failure_examples, write_augmented_splits
from wordoku_ai.solve_eval import filter_records_by_example_ids, load_torch_predictor


def load_report_outcomes(path: str | Path) -> dict[str, dict[str, Any]]:
    """Return per-record solve outcomes from a full solve report."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    outcomes: dict[str, dict[str, Any]] = {}
    for row in report.get("records", []):
        record_id = row.get("id") or row.get("puzzle_id") or row.get("record_id")
        if not isinstance(record_id, str):
            continue
        outcomes[record_id] = {
            "id": record_id,
            "solved": bool(row.get("solved", row.get("status") == "solved")),
            "status": row.get("status") or ("solved" if row.get("solved") else "unknown"),
            "filled_count": row.get("filled_count") or row.get("filledCount") or row.get("filled"),
        }
    return outcomes


def compare_outcome_reports(baseline_report_path: str | Path, challenger_report_paths: list[str | Path]) -> dict[str, Any]:
    """Compare baseline/challenger reports using inference-time outcomes only.

    The summary is intended for train-only reports. It never consults ground-truth
    solutions directly; it uses only the reports' solved/status/fill fields.
    """
    baseline = load_report_outcomes(baseline_report_path)
    challenger_outcomes = [load_report_outcomes(path) for path in challenger_report_paths]
    baseline_solved = {rid for rid, outcome in baseline.items() if outcome["solved"]}
    baseline_missed = set(baseline) - baseline_solved
    common_ids = set(baseline)
    for outcomes in challenger_outcomes:
        common_ids &= set(outcomes)

    challenger_rows = []
    union_solved: set[str] = set(baseline_solved)
    solved_disagreements: set[str] = set()
    status_disagreements: set[str] = set()
    filled_disagreements: set[str] = set()
    baseline_misses_helped: set[str] = set()
    all_outcome_sets = [baseline, *challenger_outcomes]

    for path, outcomes in zip(challenger_report_paths, challenger_outcomes):
        solved = {rid for rid, outcome in outcomes.items() if outcome["solved"]}
        union_solved |= solved
        common_with_baseline = set(baseline) & set(outcomes)
        helps = sorted(rid for rid in common_with_baseline if rid in baseline_missed and outcomes[rid]["solved"])
        hurts = sorted(rid for rid in common_with_baseline if rid in baseline_solved and not outcomes[rid]["solved"])
        solved_diff = sorted(
            rid
            for rid in common_with_baseline
            if baseline[rid]["solved"] != outcomes[rid]["solved"]
        )
        status_diff = sorted(
            rid
            for rid in common_with_baseline
            if baseline[rid].get("status") != outcomes[rid].get("status")
        )
        filled_diff = sorted(
            rid
            for rid in common_with_baseline
            if baseline[rid].get("filled_count") != outcomes[rid].get("filled_count")
        )
        baseline_misses_helped.update(helps)
        solved_disagreements.update(solved_diff)
        status_disagreements.update(status_diff)
        filled_disagreements.update(filled_diff)
        challenger_rows.append(
            {
                "report_path": str(path),
                "solve_count": len(solved),
                "record_count": len(outcomes),
                "common_record_count": len(common_with_baseline),
                "helps_baseline_count": len(helps),
                "hurts_baseline_count": len(hurts),
                "helps_baseline_ids": helps,
                "hurts_baseline_ids": hurts,
                "solved_diff_count": len(solved_diff),
                "status_diff_count": len(status_diff),
                "filled_diff_count": len(filled_diff),
                "duplicate_level": "near_duplicate" if len(solved_diff) <= 2 and not helps else "interesting",
            }
        )

    none_solved = sorted(
        rid
        for rid in common_ids
        if all(not outcomes[rid]["solved"] for outcomes in all_outcome_sets)
    )
    all_solved = sorted(
        rid
        for rid in common_ids
        if all(outcomes[rid]["solved"] for outcomes in all_outcome_sets)
    )
    disagreements = sorted(solved_disagreements | status_disagreements | filled_disagreements)
    return {
        "baseline": {
            "report_path": str(baseline_report_path),
            "solve_count": len(baseline_solved),
            "record_count": len(baseline),
            "baseline_missed_ids": sorted(baseline_missed),
            "baseline_missed_count": len(baseline_missed),
        },
        "challengers": challenger_rows,
        "interesting_puzzles": {
            "baseline_misses": sorted(baseline_missed),
            "baseline_misses_helped": sorted(baseline_misses_helped),
            "disagreements": disagreements,
            "none_solved": none_solved,
        },
        "common_record_count": len(common_ids),
        "union_solved_count": len(union_solved),
        "union_gain_over_baseline": len(union_solved) - len(baseline_solved),
        "all_solved_count": len(all_solved),
        "none_solved_count": len(none_solved),
    }


def select_target_ids(summary: dict[str, Any], mode: str) -> list[str]:
    interesting = summary.get("interesting_puzzles", {})
    if mode == "baseline_misses":
        return list(interesting.get("baseline_misses", []))
    if mode == "challenger_help":
        return list(interesting.get("baseline_misses_helped", []))
    if mode == "none_solved":
        return list(interesting.get("none_solved", []))
    if mode == "disagreements":
        return list(interesting.get("disagreements", []))
    if mode == "all_targeted":
        out: list[str] = []
        for key in ("baseline_misses", "baseline_misses_helped", "disagreements", "none_solved"):
            out.extend(interesting.get(key, []))
        return sorted(set(out))
    raise ValueError("mode must be baseline_misses, challenger_help, none_solved, disagreements, or all_targeted")


def write_targeted_failure_dataset(
    raw_path: str | Path,
    baseline_model_path: str | Path,
    output_examples_path: str | Path,
    *,
    baseline_report_path: str | Path,
    challenger_report_paths: tuple[str | Path, ...] = (),
    ids_from_examples: str | Path | None = None,
    splits_dir: str | Path | None = None,
    augmented_output_dir: str | Path | None = None,
    selection_mode: str = "all_targeted",
    max_steps: int = 81,
    max_examples_per_record: int | None = None,
    min_true_rank: int = 2,
    device_name: str = "auto",
) -> dict[str, Any]:
    summary = compare_outcome_reports(baseline_report_path, list(challenger_report_paths))
    target_ids = select_target_ids(summary, selection_mode)
    records = list(load_jsonl(raw_path))
    if ids_from_examples is not None:
        allowed_records = filter_records_by_example_ids(records, ids_from_examples)
        allowed_ids = {record.get("id") for record in allowed_records if isinstance(record.get("id"), str)}
        dropped = [record_id for record_id in target_ids if record_id not in allowed_ids]
        target_ids = [record_id for record_id in target_ids if record_id in allowed_ids]
    else:
        allowed_ids = None
        dropped = []
    selected_records = [record for record in records if record.get("id") in set(target_ids)]
    if importlib.util.find_spec("torch") is None:
        raise ModuleNotFoundError("PyTorch is not installed. Install with `python3 -m pip install -e '.[torch]'`.")
    predictor = load_torch_predictor(baseline_model_path, device_name=device_name)
    examples = mine_failure_examples(selected_records, predictor, max_steps=max_steps, max_examples_per_record=max_examples_per_record, min_true_rank=min_true_rank)
    output_examples_path = Path(output_examples_path)
    output_examples_path.parent.mkdir(parents=True, exist_ok=True)
    output_examples_path.write_text("\n".join(json.dumps(example, separators=(",", ":")) for example in examples) + ("\n" if examples else ""), encoding="utf-8")
    result = {
        "summary": summary,
        "selected_ids": target_ids,
        "selected_count": len(target_ids),
        "allowed_id_count": len(allowed_ids) if allowed_ids is not None else None,
        "dropped_not_allowed_count": len(dropped),
        "output_examples_path": str(output_examples_path),
        "example_count": len(examples),
        "selection_mode": selection_mode,
    }
    if splits_dir is not None and augmented_output_dir is not None:
        result["augmented_splits"] = write_augmented_splits(splits_dir, output_examples_path, augmented_output_dir)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mine leakage-safe targeted failure examples from train-only reports.")
    parser.add_argument("raw_path")
    parser.add_argument("--baseline-model-path", required=True)
    parser.add_argument("--baseline-report-path", required=True)
    parser.add_argument("--challenger-report-path", action="append", default=[])
    parser.add_argument("--output-examples-path", required=True)
    parser.add_argument("--ids-from-examples", default=None)
    parser.add_argument("--selection-mode", default="all_targeted")
    parser.add_argument("--max-steps", type=int, default=81)
    parser.add_argument("--max-examples-per-record", type=int, default=None)
    parser.add_argument("--min-true-rank", type=int, default=2)
    parser.add_argument("--augment-splits-dir", default=None)
    parser.add_argument("--augmented-output-dir", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    try:
        if importlib.util.find_spec("torch") is None:
            raise ModuleNotFoundError("PyTorch is not installed. Install with `python3 -m pip install -e '.[torch]'`.")
        summary = write_targeted_failure_dataset(
            args.raw_path,
            args.baseline_model_path,
            args.output_examples_path,
            baseline_report_path=args.baseline_report_path,
            challenger_report_paths=tuple(args.challenger_report_path),
            ids_from_examples=args.ids_from_examples,
            splits_dir=args.augment_splits_dir,
            augmented_output_dir=args.augmented_output_dir,
            selection_mode=args.selection_mode,
            max_steps=args.max_steps,
            max_examples_per_record=args.max_examples_per_record,
            min_true_rank=args.min_true_rank,
            device_name=args.device,
        )
    except (OSError, ValueError, ModuleNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
