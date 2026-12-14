"""Run comparable solve-evaluation sweeps across search strategies."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

from wordoku_ai.data import load_jsonl
from wordoku_ai.solve_eval import (
    ValuePredictor,
    filter_records_by_example_ids,
    load_torch_predictor,
    write_solve_report,
)
from wordoku_ai.progress import ProgressBar, progress_enabled


@dataclass(frozen=True)
class SolveConfig:
    name: str
    strategy: str
    beam_width: int = 4
    max_nodes: int = 1000
    max_seconds: float | None = None
    adaptive_attempts: tuple[tuple[int, int, float | None], ...] | None = None


class TemperatureScaledPredictor:
    """Wrap a predictor and temperature-scale ranked probabilities."""

    def __init__(self, predictor: ValuePredictor, *, temperature: float) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.predictor = predictor
        self.temperature = temperature

    def rank_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_index: int,
    ) -> list[tuple[int, float]]:
        ranking = self.predictor.rank_values(record, puzzle, cell_index)
        if not ranking or self.temperature == 1.0:
            return ranking
        scaled = [
            (value, math.pow(max(probability, 1e-12), 1.0 / self.temperature))
            for value, probability in ranking
        ]
        total = sum(probability for _, probability in scaled)
        if total <= 0:
            return ranking
        return [(value, probability / total) for value, probability in scaled]


def parse_config(value: str) -> SolveConfig:
    """Parse config strings like ``greedy``, ``beam:8:2000``, or ``adaptive:32:8000,64:16000``."""
    if value.startswith("backtrack:"):
        budget = int(value.split(":")[1])
        if budget < 1:
            raise ValueError("backtracking budget must be positive")
        return SolveConfig(name=f"backtrack{budget}", strategy="backtrack", max_nodes=budget)
    if value == "greedy":
        return SolveConfig(name="greedy", strategy="greedy")

    if value.startswith("adaptive:"):
        attempts = _parse_adaptive_attempts(value)
        name = "adaptive-" + "-".join(
            f"{width}-cap{nodes}" + (f"-{seconds}s" if seconds is not None else "")
            for width, nodes, seconds in attempts
        )
        return SolveConfig(name=name, strategy="adaptive_beam", adaptive_attempts=tuple(attempts))

    parts = value.split(":")
    if len(parts) not in {2, 3, 4} or parts[0] != "beam":
        raise ValueError(
            "config must be `greedy`, `beam:<width>[:max_nodes[:max_seconds]]`, or `adaptive:<width:max_nodes[:max_seconds],...>`"
        )

    beam_width = int(parts[1])
    max_nodes = int(parts[2]) if len(parts) >= 3 else 1000
    max_seconds = float(parts[3]) if len(parts) == 4 else None
    if beam_width < 1:
        raise ValueError("beam width must be at least 1")
    if max_nodes < 1:
        raise ValueError("max nodes must be at least 1")
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("max seconds must be positive")

    return SolveConfig(
        name=f"beam{beam_width}-cap{max_nodes}"
        + (f"-{max_seconds}s" if max_seconds is not None else ""),
        strategy="beam",
        beam_width=beam_width,
        max_nodes=max_nodes,
        max_seconds=max_seconds,
    )


def _parse_adaptive_attempts(value: str) -> list[tuple[int, int, float | None]]:
    attempts_spec = value.split(":", 1)[1]
    attempts: list[tuple[int, int, float | None]] = []
    for attempt_spec in attempts_spec.split(","):
        parts = attempt_spec.split(":")
        if len(parts) not in {2, 3}:
            raise ValueError(
                "adaptive config attempts must be `beam:max_nodes[:max_seconds]` entries"
            )
        beam_width = int(parts[0])
        max_nodes = int(parts[1])
        max_seconds = float(parts[2]) if len(parts) == 3 else None
        if beam_width < 1 or max_nodes < 1 or (max_seconds is not None and max_seconds <= 0):
            raise ValueError(
                "adaptive config attempts must use positive beam widths, max nodes, and max seconds"
            )
        attempts.append((beam_width, max_nodes, max_seconds))
    if not attempts:
        raise ValueError("adaptive config must include at least one attempt")
    return attempts


DEFAULT_CONFIGS = tuple(parse_config(value) for value in ("greedy", "beam:4:1000", "beam:8:2000"))


def write_solve_sweep(
    records: list[dict[str, Any]],
    predictor: ValuePredictor,
    *,
    configs: list[SolveConfig],
    output_path: str | Path,
    markdown_path: str | Path,
    reports_dir: str | Path,
    model_path: str | Path,
    temperature: float = 1.0,
    prune_contradictions: bool = False,
    cell_selector: str = "mrv",
    score_mode: str = "log_prob",
    progress: bool | None = None,
) -> dict[str, Any]:
    """Run each solve config and write aggregate JSON plus Markdown summary."""
    output_path = Path(output_path)
    markdown_path = Path(markdown_path)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    if len({c.name for c in configs}) != len(configs):
        raise ValueError("duplicate sweep names would overwrite reports")
    if temperature != 1.0:
        if isinstance(predictor, str):
            raise ValueError("temperature scaling requires a model")
        predictor = TemperatureScaledPredictor(predictor, temperature=temperature)
    rows = []
    progress_bar = ProgressBar(len(configs), "solve-sweep", enabled=progress_enabled(progress))
    for config_index, config in enumerate(configs, start=1):
        report_path = reports_dir / f"{config.name}.json"
        report = write_solve_report(
            records,
            predictor,
            report_path,
            strategy=config.strategy,
            beam_width=config.beam_width,
            max_nodes=config.max_nodes,
            max_seconds=config.max_seconds,
            adaptive_attempts=list(config.adaptive_attempts)
            if config.adaptive_attempts is not None
            else None,
            prune_contradictions=prune_contradictions,
            cell_selector=cell_selector,
            score_mode=score_mode,
            model_path=model_path,
            progress=progress_enabled(progress),
        )
        rows.append(_row_from_report(config, report))
        progress_bar.update(config_index, postfix=config.name)
    progress_bar.close()

    sweep = {
        "sweep_type": "solve_strategy_sweep",
        "model_path": str(model_path) if model_path else None,
        "policy": predictor if isinstance(predictor, str) else "model",
        "temperature": temperature,
        "prune_contradictions": prune_contradictions,
        "cell_selector": cell_selector,
        "score_mode": score_mode,
        "output_path": str(output_path),
        "markdown_path": str(markdown_path),
        "reports_dir": str(reports_dir),
        "record_count": len(records),
        "configs": [
            {
                key: row[key]
                for key in (
                    "name",
                    "strategy",
                    "beam_width",
                    "max_nodes",
                    "max_seconds",
                    "adaptive_attempts",
                    "prune_contradictions",
                    "cell_selector",
                    "score_mode",
                )
            }
            for row in rows
        ],
        "results": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(sweep, indent=2) + "\n", encoding="utf-8")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(_markdown_table(sweep), encoding="utf-8")
    return sweep


def _row_from_report(config: SolveConfig, report: dict[str, Any]) -> dict[str, Any]:
    difficulty = report["difficulty"]
    return {
        "name": config.name,
        "strategy": report["strategy"],
        "beam_width": report["beam_width"],
        "max_nodes": report["max_nodes"],
        "max_seconds": report["max_seconds"],
        "adaptive_attempts": report.get("adaptive_attempts"),
        "prune_contradictions": report.get("prune_contradictions"),
        "cell_selector": report.get("cell_selector"),
        "score_mode": report.get("score_mode"),
        "report_path": report["report_path"],
        "record_count": report["record_count"],
        "solved_count": report["solved_count"],
        "solve_rate": report["solve_rate"],
        "easy_solve_rate": difficulty.get("easy", {}).get("solve_rate"),
        "medium_solve_rate": difficulty.get("medium", {}).get("solve_rate"),
        "hard_solve_rate": difficulty.get("hard", {}).get("solve_rate"),
        "total_model_calls": report["total_model_calls"],
        "average_model_calls": report["average_model_calls"],
        "average_nodes_expanded": report["average_nodes_expanded"],
        "average_solve_seconds": report["average_solve_seconds"],
        "median_solve_seconds": report["median_solve_seconds"],
        **{
            key: report[key]
            for key in (
                "status_counts",
                "wall_seconds",
                "p95_solve_seconds",
                "forced_moves",
                "total_nodes_expanded",
                "branch_accuracy",
                "branch_correct",
                "branch_decisions",
            )
        },
    }


def _markdown_table(sweep: dict[str, Any]) -> str:
    lines = [
        "# Solve Strategy Sweep",
        "",
        f"- Model: `{sweep['model_path']}`",
        f"- Records: {sweep['record_count']}",
        f"- Aggregate JSON: `{sweep['output_path']}`",
        "",
        "| Strategy | Solved | Solve rate | Easy | Medium | Hard | Avg calls | Avg nodes | Wall s | p95 s | Branch top-1 | Report |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in sweep["results"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["name"],
                    f"{row['solved_count']}/{row['record_count']}",
                    _format_float(row["solve_rate"]),
                    _format_optional_float(row["easy_solve_rate"]),
                    _format_optional_float(row["medium_solve_rate"]),
                    _format_optional_float(row["hard_solve_rate"]),
                    _format_float(row["average_model_calls"]),
                    _format_float(row["average_nodes_expanded"]),
                    _format_float(row["wall_seconds"]),
                    _format_float(row["p95_solve_seconds"]),
                    _format_optional_float(row["branch_accuracy"]),
                    f"`{row['report_path']}`",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _format_float(value: float) -> str:
    return f"{value:.4f}"


def _format_optional_float(value: float | None) -> str:
    return "" if value is None else _format_float(value)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or "--manifest" in argv:
        from wordoku_ai.champion import main as replay

        return replay(argv, sweep=True)
    parser = argparse.ArgumentParser(
        description="Run a comparable sweep of Wordoku solve strategies."
    )
    parser.add_argument("raw_path", help="Path to raw Wordoku JSONL records")
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--baseline", choices=["uniform", "lcv"])
    policy.add_argument("--model-path", help="Path to a supported torch checkpoint")
    parser.add_argument(
        "--ids-from-examples",
        default=None,
        help="Optional examples JSONL whose puzzle_id values select raw records to evaluate",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--config",
        action="append",
        default=None,
        help="Solve config: greedy, beam:<width>[:max_nodes[:max_seconds]], or adaptive:<w:n[:s],...>. Repeatable.",
    )
    parser.add_argument(
        "--output-path",
        default="experiments/runs/solve_sweep.json",
        help="Path to write aggregate sweep JSON",
    )
    parser.add_argument(
        "--markdown-path",
        default="experiments/runs/solve_sweep.md",
        help="Path to write Markdown comparison table",
    )
    parser.add_argument(
        "--reports-dir",
        default="experiments/runs/solve_sweep_reports",
        help="Directory for per-config detailed solve reports",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature for beam rank probabilities; 1.0 leaves probabilities unchanged",
    )
    parser.add_argument("--prune-contradictions", action="store_true")
    parser.add_argument("--cell-selector", default="mrv")
    parser.add_argument("--score-mode", default="log_prob")
    parser.add_argument(
        "--progress", dest="progress", action="store_true", help="Force progress output"
    )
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

        configs = (
            [parse_config(value) for value in args.config] if args.config else list(DEFAULT_CONFIGS)
        )
        predictor = args.baseline or load_torch_predictor(args.model_path, device_name=args.device)
        if args.temperature <= 0:
            raise ValueError("temperature must be positive")
        sweep = write_solve_sweep(
            records,
            predictor,
            configs=configs,
            output_path=args.output_path,
            markdown_path=args.markdown_path,
            reports_dir=args.reports_dir,
            model_path=args.model_path,
            temperature=args.temperature,
            prune_contradictions=args.prune_contradictions,
            cell_selector=args.cell_selector,
            score_mode=args.score_mode,
            progress=args.progress,
        )
    except (OSError, ValueError, ModuleNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(sweep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
