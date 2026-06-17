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
from typing import Any, Protocol, cast

from wordoku_ai.data import VALID_VALUES, load_jsonl, validate_record
from wordoku_ai.split import load_examples
from wordoku_ai.progress import ProgressBar, progress_enabled
from wordoku_ai.train import FEATURE_COUNT, feature_vector_from_example
from wordoku_ai.train_torch import _mask_illegal_logits, _require_torch, _resolve_device, build_model


CLASS_COUNT = 9


class ValuePredictor(Protocol):
    """Predict values for selected blank cells in the current puzzle state."""

    def predict_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_indices: list[int],
    ) -> dict[int, int]:
        ...

    def rank_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_index: int,
    ) -> list[tuple[int, float]]:
        ...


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

    def predict_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_indices: list[int],
    ) -> dict[int, int]:
        if not cell_indices:
            return {}

        features = []
        candidate_masks = []
        for cell_index in cell_indices:
            features.append(
                feature_vector_from_example(
                    {
                        "puzzle_id": record["id"],
                        "puzzle": puzzle,
                        "cell_index": cell_index,
                    }
                )
            )
            mask = [False] * CLASS_COUNT
            candidates = legal_candidates_for_puzzle(puzzle, cell_index)
            if not candidates:
                candidates = set(range(CLASS_COUNT))
            for candidate in candidates:
                mask[candidate] = True
            candidate_masks.append(mask)

        with self.torch.no_grad():
            feature_tensor = self.torch.tensor(features, dtype=self.torch.float32, device=self.device)
            mask_tensor = self.torch.tensor(candidate_masks, dtype=self.torch.bool, device=self.device)
            logits = _mask_illegal_logits(self.model(feature_tensor), mask_tensor)
            predictions = logits.argmax(dim=1).cpu().tolist()

        return {
            cell_index: int(prediction)
            for cell_index, prediction in zip(cell_indices, predictions)
        }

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
    record: dict[str, Any],
    predictor: ValuePredictor,
    *,
    strategy: str = "greedy",
    max_steps: int = 81,
    beam_width: int = 4,
    max_nodes: int = 1000,
    max_seconds: float | None = None,
    prune_contradictions: bool = False,
    cell_selector: str = "mrv",
    score_mode: str = "log_prob",
) -> dict[str, Any]:
    """Attempt to solve one puzzle by repeatedly filling model-selected cells."""
    errors = validate_record(record)
    if errors:
        raise ValueError("Invalid record: " + "; ".join(errors))
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if strategy not in {"greedy", "beam"}:
        raise ValueError("strategy must be greedy or beam")
    if cell_selector not in {"mrv", "first", "max_candidates", "top_confidence"}:
        raise ValueError("cell_selector must be mrv, first, max_candidates, or top_confidence")
    if score_mode not in {"log_prob", "rank", "rank_penalty", "prob"}:
        raise ValueError("score_mode must be log_prob, rank, rank_penalty, or prob")
    if beam_width < 1:
        raise ValueError("beam_width must be at least 1")
    if max_nodes < 1:
        raise ValueError("max_nodes must be at least 1")
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("max_seconds must be positive")

    if strategy == "beam":
        return _evaluate_record_beam(
            record,
            predictor,
            max_steps=max_steps,
            beam_width=beam_width,
            max_nodes=max_nodes,
            max_seconds=max_seconds,
            prune_contradictions=prune_contradictions,
            cell_selector=cell_selector,
            score_mode=score_mode,
        )

    if strategy != "greedy":
        raise AssertionError("unreachable")

    started_at = time.perf_counter()
    puzzle = [-1 if value is None else value for value in record["puzzle"]["cells"]]
    solution = record["solution"]["cells"]
    blank_count = sum(1 for value in puzzle if value == -1)
    model_calls = 0
    filled_count = 0
    incorrect_predictions = 0
    illegal_predictions = 0
    nodes_expanded = 0
    status = "max_steps"

    for _ in range(max_steps):
        blank_indices = [index for index, value in enumerate(puzzle) if value == -1]
        if not blank_indices:
            status = "solved"
            break

        candidates_by_cell = {
            index: legal_candidates_for_puzzle(puzzle, index)
            for index in blank_indices
        }
        selectable = {
            index: candidates
            for index, candidates in candidates_by_cell.items()
            if candidates
        }
        if not selectable:
            status = "stuck_no_candidates"
            break

        cell_index = _select_cell(selectable, predictor, record, puzzle, cell_selector)
        candidates = selectable[cell_index]
        predictions = predictor.predict_values(record, puzzle, [cell_index])
        model_calls += 1
        nodes_expanded += 1
        predicted_value = predictions.get(cell_index)

        if predicted_value not in VALID_VALUES or predicted_value not in candidates:
            illegal_predictions += 1
            status = "illegal_prediction"
            break

        if predicted_value != solution[cell_index]:
            incorrect_predictions += 1
            status = "wrong_prediction"
            break

        puzzle[cell_index] = predicted_value
        filled_count += 1
    else:
        if all(value != -1 for value in puzzle):
            status = "solved"

    solve_seconds = time.perf_counter() - started_at
    solved = status == "solved"
    return {
        "id": record["id"],
        "difficulty": record["difficulty"],
        "strategy": strategy,
        "given_count": record["puzzle"]["givenCount"],
        "blank_count": blank_count,
        "solved": solved,
        "status": status,
        "model_calls": model_calls,
        "nodes_expanded": nodes_expanded,
        "filled_count": filled_count,
        "incorrect_predictions": incorrect_predictions,
        "illegal_predictions": illegal_predictions,
        "solve_seconds": solve_seconds,
    }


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
    results = []
    bar = ProgressBar(len(records), "solve-eval", enabled=progress_enabled(progress))
    for index, record in enumerate(records, start=1):
        if strategy == "adaptive_beam":
            if adaptive_attempts is None:
                raise ValueError("adaptive_attempts must be provided for adaptive_beam strategy")
            result = evaluate_record_adaptive_beam(
                record,
                predictor,
                adaptive_attempts,
                max_steps=max_steps,
                prune_contradictions=prune_contradictions,
                cell_selector=cell_selector,
                score_mode=score_mode,
            )
        else:
            result = evaluate_record(
                record,
                predictor,
                strategy=strategy,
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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def filter_records_by_example_ids(
    records: list[dict[str, Any]],
    examples_path: str | Path,
) -> list[dict[str, Any]]:
    """Keep raw records whose ids appear in a supervised examples JSONL file."""
    examples = load_examples(examples_path)
    puzzle_ids = {
        example["puzzle_id"]
        for example in examples
        if isinstance(example.get("puzzle_id"), str)
    }
    return [record for record in records if record.get("id") in puzzle_ids]


def legal_candidates_for_puzzle(puzzle: list[int], cell_index: int) -> set[int]:
    """Return legal row/column/box candidates for a puzzle state using -1 blanks."""
    if cell_index < 0 or cell_index >= 81 or puzzle[cell_index] != -1:
        return set()

    row = cell_index // 9
    col = cell_index % 9
    box_row = (row // 3) * 3
    box_col = (col // 3) * 3

    used = set()
    used.update(value for value in puzzle[row * 9 : row * 9 + 9] if value != -1)
    used.update(puzzle[r * 9 + col] for r in range(9) if puzzle[r * 9 + col] != -1)
    used.update(
        puzzle[r * 9 + c]
        for r in range(box_row, box_row + 3)
        for c in range(box_col, box_col + 3)
        if puzzle[r * 9 + c] != -1
    )
    return VALID_VALUES - used


def evaluate_record_adaptive_beam(
    record: dict[str, Any],
    predictor: ValuePredictor,
    attempts: list[tuple[int, int, float | None]],
    *,
    max_steps: int = 81,
    prune_contradictions: bool = False,
    cell_selector: str = "mrv",
    score_mode: str = "log_prob",
) -> dict[str, Any]:
    """Run beam attempts sequentially until one solves the record."""
    if not attempts:
        raise ValueError("attempts must not be empty")

    adaptive_attempts: list[dict[str, Any]] = []
    aggregate: dict[str, Any] | None = None
    total_model_calls = 0
    total_nodes_expanded = 0
    total_solve_seconds = 0.0

    for beam_width, max_nodes, max_seconds in attempts:
        attempt = _evaluate_record_beam(
            record,
            predictor,
            max_steps=max_steps,
            beam_width=beam_width,
            max_nodes=max_nodes,
            max_seconds=max_seconds,
            prune_contradictions=prune_contradictions,
            cell_selector=cell_selector,
            score_mode=score_mode,
        )
        adaptive_attempts.append(
            {
                "beam_width": beam_width,
                "max_nodes": max_nodes,
                "max_seconds": max_seconds,
                "status": attempt["status"],
                "solved": attempt["solved"],
                "model_calls": attempt["model_calls"],
                "nodes_expanded": attempt["nodes_expanded"],
                "solve_seconds": attempt["solve_seconds"],
            }
        )
        total_model_calls += attempt["model_calls"]
        total_nodes_expanded += attempt["nodes_expanded"]
        total_solve_seconds += attempt["solve_seconds"]
        aggregate = attempt
        if attempt["solved"]:
            break

    assert aggregate is not None
    result = dict(aggregate)
    result["strategy"] = "adaptive_beam"
    result["model_calls"] = total_model_calls
    result["nodes_expanded"] = total_nodes_expanded
    result["solve_seconds"] = total_solve_seconds
    result["adaptive_attempts"] = adaptive_attempts
    return result


def _evaluate_record_beam(
    record: dict[str, Any],
    predictor: ValuePredictor,
    *,
    max_steps: int,
    beam_width: int,
    max_nodes: int,
    max_seconds: float | None,
    prune_contradictions: bool,
    cell_selector: str,
    score_mode: str,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    initial_puzzle = [-1 if value is None else value for value in record["puzzle"]["cells"]]
    solution = record["solution"]["cells"]
    blank_count = sum(1 for value in initial_puzzle if value == -1)
    frontier: list[tuple[float, list[int], int]] = [(0.0, initial_puzzle, 0)]
    model_calls = 0
    nodes_expanded = 0
    illegal_predictions = 0
    best_filled_count = 0
    status = "exhausted"

    while frontier and nodes_expanded < max_nodes:
        if max_seconds is not None and time.perf_counter() - started_at >= max_seconds:
            status = "max_seconds"
            break

        next_frontier: list[tuple[float, list[int], int]] = []
        for score, puzzle, filled_count in frontier:
            if nodes_expanded >= max_nodes:
                status = "max_nodes"
                break
            if max_seconds is not None and time.perf_counter() - started_at >= max_seconds:
                status = "max_seconds"
                break

            blank_indices = [index for index, value in enumerate(puzzle) if value == -1]
            if not blank_indices:
                if puzzle == solution:
                    return _beam_result(
                        record,
                        started_at=started_at,
                        blank_count=blank_count,
                        status="solved",
                        model_calls=model_calls,
                        nodes_expanded=nodes_expanded,
                        filled_count=filled_count,
                        illegal_predictions=illegal_predictions,
                        beam_width=beam_width,
                        max_nodes=max_nodes,
                        max_seconds=max_seconds,
                        prune_contradictions=prune_contradictions,
                        cell_selector=cell_selector,
                        score_mode=score_mode,
                    )
                status = "completed_wrong"
                continue

            candidates_by_cell = {
                index: legal_candidates_for_puzzle(puzzle, index)
                for index in blank_indices
            }
            selectable = {
                index: candidates
                for index, candidates in candidates_by_cell.items()
                if candidates
            }
            if prune_contradictions and len(selectable) != len(candidates_by_cell):
                status = "contradiction_pruned"
                continue
            if not selectable:
                status = "stuck_no_candidates"
                continue

            cell_index = _select_cell(selectable, predictor, record, puzzle, cell_selector)
            candidates = selectable[cell_index]
            rankings = _rank_values(predictor, record, puzzle, cell_index)
            model_calls += 1
            nodes_expanded += 1

            for rank, (value, probability) in enumerate(rankings):
                if value not in candidates:
                    illegal_predictions += 1
                    continue
                next_puzzle = puzzle.copy()
                next_puzzle[cell_index] = value
                next_filled_count = filled_count + 1
                best_filled_count = max(best_filled_count, next_filled_count)
                next_score = _child_score(score, probability, rank, score_mode)
                if next_puzzle == solution:
                    return _beam_result(
                        record,
                        started_at=started_at,
                        blank_count=blank_count,
                        status="solved",
                        model_calls=model_calls,
                        nodes_expanded=nodes_expanded,
                        filled_count=next_filled_count,
                        illegal_predictions=illegal_predictions,
                        beam_width=beam_width,
                        max_nodes=max_nodes,
                        max_seconds=max_seconds,
                        prune_contradictions=prune_contradictions,
                        cell_selector=cell_selector,
                        score_mode=score_mode,
                    )
                next_frontier.append((next_score, next_puzzle, next_filled_count))

        if status in {"max_nodes", "max_seconds"}:
            break
        frontier = sorted(next_frontier, key=lambda item: item[0], reverse=True)[:beam_width]

    if nodes_expanded >= max_nodes and status not in {"solved", "max_seconds"}:
        status = "max_nodes"

    return _beam_result(
        record,
        started_at=started_at,
        blank_count=blank_count,
        status=status,
        model_calls=model_calls,
        nodes_expanded=nodes_expanded,
        filled_count=best_filled_count,
        illegal_predictions=illegal_predictions,
        beam_width=beam_width,
        max_nodes=max_nodes,
        max_seconds=max_seconds,
        prune_contradictions=prune_contradictions,
        cell_selector=cell_selector,
        score_mode=score_mode,
    )


def _beam_result(
    record: dict[str, Any],
    *,
    started_at: float,
    blank_count: int,
    status: str,
    model_calls: int,
    nodes_expanded: int,
    filled_count: int,
    illegal_predictions: int,
    beam_width: int,
    max_nodes: int,
    max_seconds: float | None,
    prune_contradictions: bool,
    cell_selector: str,
    score_mode: str,
) -> dict[str, Any]:
    solved = status == "solved"
    return {
        "id": record["id"],
        "difficulty": record["difficulty"],
        "strategy": "beam",
        "given_count": record["puzzle"]["givenCount"],
        "blank_count": blank_count,
        "solved": solved,
        "status": status,
        "model_calls": model_calls,
        "nodes_expanded": nodes_expanded,
        "filled_count": filled_count,
        "incorrect_predictions": 0,
        "illegal_predictions": illegal_predictions,
        "beam_width": beam_width,
        "max_nodes": max_nodes,
        "max_seconds": max_seconds,
        "prune_contradictions": prune_contradictions,
        "cell_selector": cell_selector,
        "score_mode": score_mode,
        "solve_seconds": time.perf_counter() - started_at,
    }


def _select_cell(
    selectable: dict[int, set[int]],
    predictor: ValuePredictor,
    record: dict[str, Any],
    puzzle: list[int],
    cell_selector: str,
) -> int:
    if cell_selector == "first":
        return min(selectable)
    if cell_selector == "max_candidates":
        return max(selectable, key=lambda index: (len(selectable[index]), -index))
    if cell_selector == "top_confidence":
        return max(
            (
                (
                    (_rank_values(predictor, record, puzzle, index)[0][1] if _rank_values(predictor, record, puzzle, index) else -1.0),
                    len(selectable[index]),
                    -index,
                    index,
                )
                for index in selectable
            )
        )[3]
    return min(selectable, key=lambda index: (len(selectable[index]), index))


def _child_score(parent_score: float, probability: float, rank: int, score_mode: str) -> float:
    if score_mode == "prob":
        return parent_score + probability
    if score_mode in {"rank", "rank_penalty"}:
        return parent_score - rank
    return parent_score + math.log(max(probability, 1e-12))


def _rank_values(
    predictor: ValuePredictor,
    record: dict[str, Any],
    puzzle: list[int],
    cell_index: int,
) -> list[tuple[int, float]]:
    ranker = getattr(predictor, "rank_values", None)
    if callable(ranker):
        return cast(list[tuple[int, float]], ranker(record, puzzle, cell_index))

    predictions = predictor.predict_values(record, puzzle, [cell_index])
    predicted_value = predictions.get(cell_index)
    if predicted_value not in VALID_VALUES:
        return []
    return [(predicted_value, 1.0)]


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

    return {
        "report_type": "full_puzzle_solve_eval",
        "model_path": str(model_path) if model_path is not None else None,
        "report_path": str(output_path),
        "strategy": strategy,
        "beam_width": beam_width if strategy == "beam" else None,
        "max_nodes": max_nodes if strategy == "beam" else None,
        "max_seconds": max_seconds if strategy == "beam" else None,
        "adaptive_attempts": adaptive_attempts if strategy == "adaptive_beam" else None,
        "prune_contradictions": prune_contradictions if strategy in {"beam", "adaptive_beam"} else None,
        "cell_selector": cell_selector if strategy in {"beam", "adaptive_beam"} else None,
        "score_mode": score_mode if strategy in {"beam", "adaptive_beam"} else None,
        "record_count": record_count,
        "solved_count": solved_count,
        "solve_rate": solved_count / record_count if record_count else 0.0,
        "max_steps": max_steps,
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
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Wordoku model as an iterative full-puzzle solver."
    )
    parser.add_argument("raw_path", help="Path to raw Wordoku JSONL records")
    parser.add_argument("--model-path", required=True, help="Path to a supported torch checkpoint")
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
    parser.add_argument("--strategy", choices=["greedy", "beam"], default="greedy")
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--max-nodes", type=int, default=1000)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--prune-contradictions", action="store_true")
    parser.add_argument("--cell-selector", default="mrv")
    parser.add_argument("--score-mode", default="log_prob")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--progress", dest="progress", action="store_true", help="Force progress output")
    parser.add_argument("--no-progress", dest="progress", action="store_false", help="Disable progress output")
    parser.set_defaults(progress=None)
    args = parser.parse_args(argv)

    try:
        if importlib.util.find_spec("torch") is None:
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
        predictor = load_torch_predictor(args.model_path, device_name=args.device)
        report_path = Path(args.report_path) if args.report_path else _default_report_path(args.model_path)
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
