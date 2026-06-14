"""Run and record the current best reproducible Wordoku solver configuration."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from wordoku_ai.data import load_jsonl
from wordoku_ai.solve_eval import ValuePredictor, filter_records_by_example_ids, load_torch_predictor
from wordoku_ai.solve_sweep import SolveConfig, TemperatureScaledPredictor, write_solve_sweep


DEFAULT_RAW_PATH = "data/raw/generated_levels_20260613.jsonl"
DEFAULT_TEST_EXAMPLES = "data/processed/generated_splits_20260613/test.jsonl"
DEFAULT_MODEL_PATH = "experiments/torch_mlp_h256_e20_failure_augmented_model.pt"
DEFAULT_OUTPUT_PATH = "experiments/champion_20260613.json"
DEFAULT_SWEEP_OUTPUT_PATH = "experiments/runs/champion_20260613_solve_sweep.json"
DEFAULT_MARKDOWN_PATH = "experiments/runs/champion_20260613_solve_sweep.md"
DEFAULT_REPORTS_DIR = "experiments/runs/champion_20260613_solve_sweep_reports"
DEFAULT_TRAINING_RUN_PATH = "experiments/runs/torch_mlp_h256_e20_failure_augmented.json"
DEFAULT_TEMPERATURE = 1.5
DEFAULT_BEAM_WIDTH = 32
DEFAULT_MAX_NODES = 8000


def write_champion_report(
    records: list[dict[str, Any]],
    predictor: ValuePredictor,
    *,
    output_path: str | Path,
    sweep_output_path: str | Path,
    markdown_path: str | Path,
    reports_dir: str | Path,
    model_path: str | Path,
    raw_path: str | Path,
    ids_from_examples: str | Path,
    training_run_path: str | Path | None = DEFAULT_TRAINING_RUN_PATH,
    temperature: float = DEFAULT_TEMPERATURE,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    max_nodes: int = DEFAULT_MAX_NODES,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Run the champion solve config and write a reproducible champion JSON."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if beam_width < 1:
        raise ValueError("beam_width must be at least 1")
    if max_nodes < 1:
        raise ValueError("max_nodes must be at least 1")

    output_path = Path(output_path)
    sweep = write_solve_sweep(
        records,
        TemperatureScaledPredictor(predictor, temperature=temperature),
        configs=[
            SolveConfig(
                name=f"beam{beam_width}",
                strategy="beam",
                beam_width=beam_width,
                max_nodes=max_nodes,
            )
        ],
        output_path=sweep_output_path,
        markdown_path=markdown_path,
        reports_dir=reports_dir,
        model_path=model_path,
        temperature=temperature,
    )
    result = sweep["results"][0]
    reproduce_command = [
        "python",
        "-m",
        "wordoku_ai.champion",
        str(raw_path),
        "--model-path",
        str(model_path),
        "--ids-from-examples",
        str(ids_from_examples),
        "--output-path",
        str(output_path),
        "--sweep-output-path",
        str(sweep_output_path),
        "--markdown-path",
        str(markdown_path),
        "--reports-dir",
        str(reports_dir),
        "--temperature",
        str(temperature),
        "--beam-width",
        str(beam_width),
        "--max-nodes",
        str(max_nodes),
    ]
    if training_run_path is not None:
        reproduce_command.extend(["--training-run-path", str(training_run_path)])

    champion = {
        "champion_type": "wordoku_solver_champion",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "dataset": {
            "raw_path": str(raw_path),
            "ids_from_examples": str(ids_from_examples),
            "record_count": len(records),
        },
        "model": {
            "path": str(model_path),
            "known_training_run": str(training_run_path) if training_run_path is not None else None,
        },
        "solver": {
            "strategy": "beam",
            "beam_width": beam_width,
            "max_nodes": max_nodes,
            "temperature": temperature,
        },
        "result": {
            "solved_count": result["solved_count"],
            "record_count": result["record_count"],
            "solve_rate": result["solve_rate"],
            "easy_solve_rate": result["easy_solve_rate"],
            "medium_solve_rate": result["medium_solve_rate"],
            "hard_solve_rate": result["hard_solve_rate"],
            "average_model_calls": result["average_model_calls"],
            "average_solve_seconds": result["average_solve_seconds"],
            "status_counts": result["status_counts"],
        },
        "artifacts": {
            "champion_report": str(output_path),
            "sweep_json": str(sweep_output_path),
            "sweep_markdown": str(markdown_path),
            "reports_dir": str(reports_dir),
        },
        "reproduce": {
            "command": reproduce_command
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(champion, indent=2) + "\n", encoding="utf-8")
    return champion


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the current Wordoku champion solver config.")
    parser.add_argument("raw_path", nargs="?", default=DEFAULT_RAW_PATH)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--ids-from-examples", default=DEFAULT_TEST_EXAMPLES)
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--sweep-output-path", default=DEFAULT_SWEEP_OUTPUT_PATH)
    parser.add_argument("--markdown-path", default=DEFAULT_MARKDOWN_PATH)
    parser.add_argument("--reports-dir", default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--training-run-path", default=DEFAULT_TRAINING_RUN_PATH)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--beam-width", type=int, default=DEFAULT_BEAM_WIDTH)
    parser.add_argument("--max-nodes", type=int, default=DEFAULT_MAX_NODES)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    args = parser.parse_args(argv)

    try:
        if importlib.util.find_spec("torch") is None:
            raise ModuleNotFoundError(
                "PyTorch is not installed. Install with `python3 -m pip install -e '.[torch]'`."
            )
        records = filter_records_by_example_ids(list(load_jsonl(args.raw_path)), args.ids_from_examples)
        predictor = load_torch_predictor(args.model_path, device_name=args.device)
        champion = write_champion_report(
            records,
            predictor,
            output_path=args.output_path,
            sweep_output_path=args.sweep_output_path,
            markdown_path=args.markdown_path,
            reports_dir=args.reports_dir,
            model_path=args.model_path,
            raw_path=args.raw_path,
            ids_from_examples=args.ids_from_examples,
            training_run_path=args.training_run_path,
            temperature=args.temperature,
            beam_width=args.beam_width,
            max_nodes=args.max_nodes,
            git_commit=_git_commit(),
        )
    except (OSError, ValueError, ModuleNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(champion, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
