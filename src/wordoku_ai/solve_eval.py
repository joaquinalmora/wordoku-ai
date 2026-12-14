"""Evaluate trained models as iterative full-puzzle solvers."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

from wordoku_ai.data import load_jsonl, validate_record
from wordoku_ai.split import source_id
from wordoku_ai.progress import ProgressBar, progress_enabled
from wordoku_ai.train import FEATURE_COUNT, feature_vector_from_example
from wordoku_ai.train_torch import _mask_illegal_logits, _require_torch, _resolve_device, build_model


from wordoku_ai.search import ValuePredictor, legal_candidates_for_puzzle, search

CLASS_COUNT = 9


class TorchMLPPredictor:
    """Value predictor backed by a trained PyTorch MLP checkpoint."""

    def __init__(self, model_path: str | Path, *, device_name: str = "auto") -> None:
        torch, _, _, _ = _require_torch()
        self.torch = torch
        self.device = _resolve_device(torch, device_name)
        checkpoint = torch.load(model_path, map_location=self.device)
        if checkpoint.get("model_type") != "torch_mlp":
            raise ValueError("checkpoint model_type must be torch_mlp")
        if checkpoint.get("feature_count") != FEATURE_COUNT:
            raise ValueError("checkpoint feature_count does not match current feature contract")
        hidden_size = checkpoint["hidden_size"]
        self.model = build_model(hidden_size=hidden_size).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def rank_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_index: int,
    ) -> list[tuple[int, float]]:
        features = feature_vector_from_example(
            {
                "puzzle_id": record["id"],
                "puzzle": puzzle,
                "cell_index": cell_index,
            }
        )
        candidates = legal_candidates_for_puzzle(puzzle, cell_index)
        if not candidates:
            return []

        mask = [False] * CLASS_COUNT
        for candidate in candidates:
            mask[candidate] = True

        with self.torch.no_grad():
            feature_tensor = self.torch.tensor([features], dtype=self.torch.float32, device=self.device)
            mask_tensor = self.torch.tensor([mask], dtype=self.torch.bool, device=self.device)
            logits = _mask_illegal_logits(self.model(feature_tensor), mask_tensor)
            probabilities = self.torch.softmax(logits, dim=1)[0].cpu().tolist()

        return sorted(
            ((candidate, float(probabilities[candidate])) for candidate in candidates),
            key=lambda item: (-item[1], item[0]),
        )


def load_torch_predictor(model_path: str | Path, *, device_name: str = "auto") -> ValuePredictor:
    """Load a supported torch checkpoint predictor by model_type."""
    torch, _, _, _ = _require_torch()
    checkpoint = torch.load(model_path, map_location="cpu")
    model_type = checkpoint.get("model_type")
    if model_type == "torch_mlp":
        return TorchMLPPredictor(model_path, device_name=device_name)
    if model_type == "torch_board_cnn":
        from wordoku_ai.train_board import TorchBoardPredictor

        return TorchBoardPredictor(model_path, device_name=device_name)
    if model_type == "torch_constraint_graph":
        from wordoku_ai.train_graph import TorchGraphPredictor

        return TorchGraphPredictor(model_path, device_name=device_name)
    if model_type == "torch_transformer":
        from wordoku_ai.train_transformer import TorchTransformerPredictor

        return TorchTransformerPredictor(model_path, device_name=device_name)
    raise ValueError(f"unsupported torch checkpoint model_type: {model_type}")


def evaluate_record(
    record,
    predictor,
    *,
    strategy="greedy",
    max_steps=81,
    beam_width=4,
    max_nodes=1000,
    max_seconds=None,
    prune_contradictions=False,
    cell_selector="mrv",
    score_mode="log_prob",
    adaptive_attempts=None,
    on_event=None,
):
    """Score only after search, including all retries, has terminated."""
    errors = validate_record(record)
    if errors:
        raise ValueError("Invalid record: " + "; ".join(errors))
    initial = [-1 if v is None else v for v in record["puzzle"]["cells"]]
    adaptive = strategy == "adaptive_beam"
    attempts = adaptive_attempts if adaptive else [(beam_width, max_nodes, max_seconds)]
    if not attempts:
        raise ValueError("adaptive_attempts must not be empty")
    runs = []
    for width, budget, seconds in attempts:
        if on_event:
            on_event(dict(type="attempt", attempt=len(runs) + 1, beam_width=width))
        run = search(
            initial,
            predictor,
            puzzle_id=record["id"],
            strategy="beam" if adaptive else strategy,
            max_steps=max_steps,
            beam_width=width,
            max_nodes=budget,
            max_seconds=seconds,
            prune_contradictions=prune_contradictions,
            cell_selector=cell_selector,
            score_mode=score_mode,
            on_event=on_event,
        )
        runs.append(run)
        if run["status"] == "complete":
            break

    solution = record["solution"]["cells"]
    # Count each distinct branching decision on a reference-consistent prefix once.
    decisions = {}
    for attempt in runs:
        for board, index, top in attempt.pop("branches"):
            if all(v == -1 or v == solution[i] for i, v in enumerate(board)):
                decisions[tuple(board), index] = top == solution[index]
        attempt["solved"] = attempt["board"] == solution
        if attempt["status"] == "complete":
            attempt["status"] = "solved" if attempt["solved"] else "completed_wrong"
    result = dict(
        run,
        id=record["id"],
        difficulty=record["difficulty"],
        strategy=strategy,
        blank_count=initial.count(-1),
        given_count=record["puzzle"]["givenCount"],
        beam_width=width if strategy in {"beam", "adaptive_beam"} else None,
        max_nodes=budget,
        max_seconds=seconds,
        prune_contradictions=prune_contradictions,
        cell_selector=cell_selector,
        score_mode=score_mode,
        branch_decisions=len(decisions),
        branch_correct=sum(decisions.values()),
        incorrect_predictions=sum(v != -1 and v != solution[i] for i, v in enumerate(run["board"])),
    )
    for key in (
        "model_calls",
        "nodes_expanded",
        "solve_seconds",
        "forced_moves",
        "illegal_predictions",
        "contradictions",
    ):
        result[key] = sum(a[key] for a in runs)
    if adaptive:
        result["adaptive_attempts"] = [
            dict(
                beam_width=w,
                max_nodes=n,
                max_seconds=t,
                **{
                    k: a[k]
                    for k in ("status", "solved", "model_calls", "nodes_expanded", "solve_seconds")
                },
            )
            for (w, n, t), a in zip(attempts, runs)
        ]
    return result


def evaluate_record_adaptive_beam(record, predictor, attempts, **settings):
    return evaluate_record(
        record, predictor, strategy="adaptive_beam", adaptive_attempts=attempts, **settings
    )


def write_solve_report(
    records: list[dict[str, Any]],
    predictor: ValuePredictor,
    output_path: str | Path,
    *,
    max_steps: int = 81,
    strategy: str = "greedy",
    beam_width: int = 4,
    max_nodes: int = 1000,
    max_seconds: float | None = None,
    adaptive_attempts: list[tuple[int, int, float | None]] | None = None,
    prune_contradictions: bool = False,
    cell_selector: str = "mrv",
    score_mode: str = "log_prob",
    model_path: str | Path | None = None,
    progress: bool | None = None,
) -> dict[str, Any]:
    """Evaluate records and write a structured full-puzzle solve report."""
    output_path = Path(output_path)
    started = time.perf_counter()
    results = []
    bar = ProgressBar(len(records), "solve-eval", enabled=progress_enabled(progress))
    for index, record in enumerate(records, start=1):
        result = evaluate_record(
            record,
            predictor,
            strategy=strategy,
            adaptive_attempts=adaptive_attempts,
            max_steps=max_steps,
            beam_width=beam_width,
            max_nodes=max_nodes,
            max_seconds=max_seconds,
            prune_contradictions=prune_contradictions,
            cell_selector=cell_selector,
            score_mode=score_mode,
        )
        results.append(result)
        bar.update(index, postfix=results[-1]["status"])
    bar.close()
    elapsed = time.perf_counter() - started
    report = _summarize_results(
        results,
        output_path=output_path,
        max_steps=max_steps,
        strategy=strategy,
        beam_width=beam_width,
        max_nodes=max_nodes,
        max_seconds=max_seconds,
        adaptive_attempts=adaptive_attempts,
        prune_contradictions=prune_contradictions,
        cell_selector=cell_selector,
        score_mode=score_mode,
        model_path=model_path,
    )
    report["wall_seconds"] = elapsed
    report["policy"] = predictor if isinstance(predictor, str) else "model"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def filter_records_by_example_ids(
    records: list[dict[str, Any]],
    examples_path: str | Path,
) -> list[dict[str, Any]]:
    """Keep raw records whose ids appear in a supervised examples JSONL file."""
    with Path(examples_path).open() as lines:
        puzzle_ids = {source_id(json.loads(line)) for line in lines if line.strip()}
    return [record for record in records if record.get("id") in puzzle_ids]


def _summarize_results(
    results: list[dict[str, Any]],
    *,
    output_path: Path,
    max_steps: int,
    strategy: str,
    beam_width: int,
    max_nodes: int,
    max_seconds: float | None,
    adaptive_attempts: list[tuple[int, int, float | None]] | None,
    prune_contradictions: bool,
    cell_selector: str,
    score_mode: str,
    model_path: str | Path | None,
) -> dict[str, Any]:
    record_count = len(results)
    solved_count = sum(1 for result in results if result["solved"])
    solve_seconds = [result["solve_seconds"] for result in results]
    model_calls = [result["model_calls"] for result in results]
    nodes_expanded = [result["nodes_expanded"] for result in results]
    status_counts = dict(Counter(result["status"] for result in results))
    difficulty = _difficulty_summary(results)
    decisions = sum(r["branch_decisions"] for r in results)
    correct = sum(r["branch_correct"] for r in results)

    return {
        "report_type": "full_puzzle_solve_eval",
        "model_path": str(model_path) if model_path is not None else None,
        "report_path": str(output_path),
        "strategy": strategy,
        "beam_width": beam_width if strategy == "beam" else None,
        "max_nodes": max_nodes if strategy != "adaptive_beam" else None,
        "max_seconds": max_seconds if strategy != "adaptive_beam" else None,
        "adaptive_attempts": adaptive_attempts if strategy == "adaptive_beam" else None,
        "prune_contradictions": prune_contradictions,
        "cell_selector": cell_selector,
        "score_mode": score_mode,
        "record_count": record_count,
        "solved_count": solved_count,
        "solve_rate": solved_count / record_count if record_count else 0.0,
        "max_steps": max_steps,
        "branch_decisions": decisions,
        "branch_correct": correct,
        "branch_accuracy": correct / decisions if decisions else None,
        "forced_moves": sum(r["forced_moves"] for r in results),
        "p95_solve_seconds": sorted(solve_seconds)[math.ceil(0.95 * record_count) - 1] if results else 0,
        "total_model_calls": sum(model_calls),
        "total_nodes_expanded": sum(nodes_expanded),
        "average_model_calls": statistics.fmean(model_calls) if model_calls else 0.0,
        "average_nodes_expanded": statistics.fmean(nodes_expanded) if nodes_expanded else 0.0,
        "average_solve_seconds": statistics.fmean(solve_seconds) if solve_seconds else 0.0,
        "median_solve_seconds": statistics.median(solve_seconds) if solve_seconds else 0.0,
        "status_counts": status_counts,
        "difficulty": difficulty,
        "records": results,
    }


def _difficulty_summary(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[result["difficulty"]].append(result)

    summary = {}
    for difficulty, difficulty_results in sorted(grouped.items()):
        count = len(difficulty_results)
        solved_count = sum(1 for result in difficulty_results if result["solved"])
        summary[difficulty] = {
            "record_count": count,
            "solved_count": solved_count,
            "solve_rate": solved_count / count if count else 0.0,
            "status_counts": dict(Counter(result["status"] for result in difficulty_results)),
        }
    return summary


def _default_report_path(model_path: str | Path) -> Path:
    return Path("experiments") / "runs" / f"{Path(model_path).stem}_solve_report.json"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or "--manifest" in argv:
        from wordoku_ai.champion import main as replay

        return replay(argv, sweep=False)
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Wordoku model as an iterative full-puzzle solver."
    )
    parser.add_argument("raw_path", help="Path to raw Wordoku JSONL records")
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--baseline", choices=["uniform", "lcv"])
    policy.add_argument("--model-path", help="Path to a supported torch checkpoint")
    parser.add_argument(
        "--report-path",
        default=None,
        help="Path to write solve report JSON; default: experiments/runs/<model>_solve_report.json",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional number of records to evaluate")
    parser.add_argument(
        "--ids-from-examples",
        default=None,
        help="Optional examples JSONL whose puzzle_id values select raw records to evaluate",
    )
    parser.add_argument("--max-steps", type=int, default=81)
    parser.add_argument("--strategy", choices=["greedy", "beam", "backtrack"], default="greedy")
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--max-nodes", type=int, default=1000)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--prune-contradictions", action="store_true")
    parser.add_argument("--cell-selector", default="mrv")
    parser.add_argument("--score-mode", default="log_prob")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--progress", dest="progress", action="store_true", help="Force progress output")
    parser.add_argument(
        "--no-progress", dest="progress", action="store_false", help="Disable progress output"
    )
    parser.set_defaults(progress=None)
    args = parser.parse_args(argv)

    try:
        if not args.baseline and importlib.util.find_spec("torch") is None:
            raise ModuleNotFoundError(
                "PyTorch is not installed. Install with `python3 -m pip install -e '.[torch]'`."
            )
        records = list(load_jsonl(args.raw_path))
        if args.ids_from_examples is not None:
            records = filter_records_by_example_ids(records, args.ids_from_examples)
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("limit must be at least 1")
            records = records[: args.limit]
        predictor = args.baseline or load_torch_predictor(args.model_path, device_name=args.device)
        report_path = (
            Path(args.report_path)
            if args.report_path
            else _default_report_path(args.model_path or args.baseline)
        )
        report = write_solve_report(
            records,
            predictor,
            report_path,
            max_steps=args.max_steps,
            strategy=args.strategy,
            beam_width=args.beam_width,
            max_nodes=args.max_nodes,
            max_seconds=args.max_seconds,
            prune_contradictions=args.prune_contradictions,
            cell_selector=args.cell_selector,
            score_mode=args.score_mode,
            model_path=args.model_path,
            progress=args.progress,
        )
    except (OSError, ValueError, ModuleNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
