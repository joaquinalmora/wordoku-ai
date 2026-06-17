"""Generate replayable Wordoku model-solver traces for the visual simulator."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any, cast

from wordoku_ai.data import VALID_VALUES, load_jsonl, validate_record
from wordoku_ai.solve_eval import ValuePredictor, legal_candidates_for_puzzle, load_torch_predictor
from wordoku_ai.solve_sweep import TemperatureScaledPredictor
from wordoku_ai.train import (
    TinySoftmaxClassifier,
    active_feature_indices_from_example,
    legal_candidates_from_example,
)


DEFAULT_RAW_PATH = "data/raw/generated_levels_20260613.jsonl"
DEFAULT_OUTPUT_DIR = "experiments/simulator"
DEFAULT_STATIC_SRC = Path(__file__).resolve().parents[2] / "simulator_static"


class OraclePredictor:
    """Debug predictor that ranks the known solution first."""

    def predict_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_indices: list[int],
    ) -> dict[int, int]:
        return {cell_index: record["solution"]["cells"][cell_index] for cell_index in cell_indices}

    def rank_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_index: int,
    ) -> list[tuple[int, float]]:
        solution_value = record["solution"]["cells"][cell_index]
        candidates = sorted(legal_candidates_for_puzzle(puzzle, cell_index))
        ranked = [(solution_value, 1.0)]
        ranked.extend((candidate, 0.05) for candidate in candidates if candidate != solution_value)
        return ranked


class TinySoftmaxPredictor:
    """Value predictor backed by the dependency-free tiny softmax JSON model."""

    def __init__(self, model_path: str | Path) -> None:
        payload = json.loads(Path(model_path).read_text(encoding="utf-8"))
        self.model = TinySoftmaxClassifier.from_dict(payload)

    def predict_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_indices: list[int],
    ) -> dict[int, int]:
        return {
            cell_index: self.rank_values(record, puzzle, cell_index)[0][0]
            for cell_index in cell_indices
            if self.rank_values(record, puzzle, cell_index)
        }

    def rank_values(
        self,
        record: dict[str, Any],
        puzzle: list[int],
        cell_index: int,
    ) -> list[tuple[int, float]]:
        example = {"puzzle_id": record["id"], "puzzle": puzzle, "cell_index": cell_index}
        candidates = legal_candidates_from_example(example)
        if not candidates:
            return []
        probabilities = self.model.predict_proba_from_indices(active_feature_indices_from_example(example))
        return sorted(
            ((candidate, float(probabilities[candidate])) for candidate in candidates),
            key=lambda item: (-item[1], item[0]),
        )


def trace_record(
    record: dict[str, Any],
    predictor: ValuePredictor,
    *,
    model_label: str,
    strategy: str = "greedy",
    temperature: float = 1.0,
    beam_width: int = 4,
    max_nodes: int = 1000,
    max_steps: int = 81,
    max_events: int = 120,
    include_search: bool = False,
    max_search_events: int = 80,
) -> dict[str, Any]:
    """Trace a single model-solver attempt into a replayable JSON structure."""
    errors = validate_record(record)
    if errors:
        raise ValueError("Invalid record: " + "; ".join(errors))
    if strategy not in {"greedy", "beam"}:
        raise ValueError("strategy must be greedy or beam")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if beam_width < 1:
        raise ValueError("beam_width must be at least 1")
    if max_nodes < 1:
        raise ValueError("max_nodes must be at least 1")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if max_events < 1:
        raise ValueError("max_events must be at least 1")
    if max_search_events < 1:
        raise ValueError("max_search_events must be at least 1")

    started_at = time.perf_counter()
    effective_predictor: ValuePredictor = (
        TemperatureScaledPredictor(predictor, temperature=temperature)
        if temperature != 1.0
        else predictor
    )
    if strategy == "beam":
        events, summary = _trace_beam(
            record,
            effective_predictor,
            beam_width=beam_width,
            max_nodes=max_nodes,
            max_events=max_events,
            include_search=include_search,
            max_search_events=max_search_events,
        )
    else:
        events, summary = _trace_greedy(
            record,
            effective_predictor,
            max_steps=max_steps,
            max_events=max_events,
        )

    summary["solve_seconds"] = time.perf_counter() - started_at
    puzzle = _puzzle_payload(record)
    return {
        "trace_type": "wordoku_solver_trace",
        "model_label": model_label,
        "strategy": strategy,
        "temperature": temperature,
        "beam_width": beam_width if strategy == "beam" else None,
        "max_nodes": max_nodes if strategy == "beam" else None,
        "puzzle": puzzle,
        "summary": summary,
        "events": events,
        **({"search_events": summary.pop("search_events", [])} if include_search and strategy == "beam" else {}),
    }


def build_simulator_payload(records: list[dict[str, Any]], model_configs: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a full simulator payload for many puzzle/model traces."""
    puzzles = [_puzzle_payload(record) for record in records]
    runs = []
    for record in records:
        for config in model_configs:
            trace = trace_record(
                record,
                config["predictor"],
                model_label=config["label"],
                strategy=config.get("strategy", "greedy"),
                temperature=config.get("temperature", 1.0),
                beam_width=config.get("beam_width", 4),
                max_nodes=config.get("max_nodes", 1000),
                max_events=config.get("max_events", 120),
            )
            runs.append(
                {
                    "id": f"{record['id']}::{config['id']}",
                    "puzzle_id": record["id"],
                    "model": {
                        "id": config["id"],
                        "label": config["label"],
                        "family": config.get("family", "model"),
                        "path": config.get("path"),
                        "notes": config.get("notes", ""),
                    },
                    "trace": trace,
                }
            )

    return {
        "payload_type": "wordoku_simulator_payload",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "puzzles": puzzles,
        "runs": runs,
    }


def write_simulator(
    records: list[dict[str, Any]],
    model_configs: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    static_src: str | Path = DEFAULT_STATIC_SRC,
) -> dict[str, Any]:
    """Write static simulator assets plus embedded trace data."""
    output_dir = Path(output_dir)
    static_src = Path(static_src)
    output_dir.mkdir(parents=True, exist_ok=True)
    _copy_static_assets(static_src, output_dir)

    payload = build_simulator_payload(records, model_configs)
    compact_payload = json.dumps(payload, separators=(",", ":"))
    data_js = "window.WORDOKU_SIMULATOR_DATA = "
    data_js += compact_payload
    data_js += ";\n"
    (output_dir / "simulator-data.js").write_text(data_js, encoding="utf-8")
    (output_dir / "simulator-data.json").write_text(compact_payload + "\n", encoding="utf-8")
    return {
        "output_dir": str(output_dir),
        "index_path": str(output_dir / "index.html"),
        "data_path": str(output_dir / "simulator-data.json"),
        "puzzle_count": len(payload["puzzles"]),
        "run_count": len(payload["runs"]),
    }


def _trace_greedy(
    record: dict[str, Any],
    predictor: ValuePredictor,
    *,
    max_steps: int,
    max_events: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    puzzle = [-1 if value is None else value for value in record["puzzle"]["cells"]]
    solution = record["solution"]["cells"]
    events = []
    model_calls = 0
    nodes_expanded = 0
    status = "max_steps"
    incorrect_predictions = 0
    illegal_predictions = 0

    for step in range(max_steps):
        blank_indices = [index for index, value in enumerate(puzzle) if value == -1]
        if not blank_indices:
            status = "solved"
            break
        selectable = _selectable_cells(puzzle, blank_indices)
        if not selectable:
            status = "stuck_no_candidates"
            break

        cell_index = min(selectable, key=lambda index: (len(selectable[index]), index))
        rankings = _rank_with_metadata(predictor, record, puzzle, cell_index)
        model_calls += 1
        nodes_expanded += 1
        if not rankings:
            status = "stuck_no_candidates"
            break

        chosen = rankings[0]
        before = puzzle.copy()
        puzzle[cell_index] = chosen["value"]
        event = _event_payload(
            record,
            step=step + 1,
            node_id=step + 1,
            parent_id=step,
            cell_index=cell_index,
            board_before=before,
            board_after=puzzle,
            rankings=rankings,
            chosen=chosen,
            score=chosen["probability"],
        )
        events.append(event)

        if chosen["value"] not in selectable[cell_index]:
            illegal_predictions += 1
            status = "illegal_prediction"
            break
        if chosen["value"] != solution[cell_index]:
            incorrect_predictions += 1
            status = "wrong_prediction"
            break
        if len(events) >= max_events:
            status = "event_limit"
            break
    else:
        if all(value != -1 for value in puzzle):
            status = "solved"

    solved = status == "solved"
    return events, {
        "solved": solved,
        "status": status,
        "filled_count": sum(1 for event in events if event["chosen"]["is_correct"]),
        "model_calls": model_calls,
        "nodes_expanded": nodes_expanded,
        "incorrect_predictions": incorrect_predictions,
        "illegal_predictions": illegal_predictions,
        "final_board": puzzle,
    }


def _trace_beam(
    record: dict[str, Any],
    predictor: ValuePredictor,
    *,
    beam_width: int,
    max_nodes: int,
    max_events: int,
    include_search: bool,
    max_search_events: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    initial = [-1 if value is None else value for value in record["puzzle"]["cells"]]
    solution = record["solution"]["cells"]
    nodes: dict[int, dict[str, Any]] = {
        0: {
            "id": 0,
            "parent_id": None,
            "board": initial,
            "event": None,
            "score": 0.0,
            "filled_count": 0,
        }
    }
    frontier: list[tuple[float, int]] = [(0.0, 0)]
    model_calls = 0
    nodes_expanded = 0
    illegal_predictions = 0
    next_node_id = 1
    best_node_id = 0
    status = "exhausted"
    search_events: list[dict[str, Any]] = []
    search_truncated = False

    while frontier and nodes_expanded < max_nodes:
        next_frontier: list[tuple[float, int]] = []
        for score, node_id in frontier:
            if nodes_expanded >= max_nodes:
                status = "max_nodes"
                break
            node = nodes[node_id]
            puzzle = node["board"]
            blank_indices = [index for index, value in enumerate(puzzle) if value == -1]
            if not blank_indices:
                if puzzle == solution:
                    status = "solved"
                    best_node_id = node_id
                    break
                status = "completed_wrong"
                continue

            selectable = _selectable_cells(puzzle, blank_indices)
            if not selectable:
                status = "stuck_no_candidates"
                if include_search and len(search_events) < max_search_events:
                    search_events.append({
                        "type": "expand",
                        "node_id": node_id,
                        "parent_id": node["parent_id"],
                        "depth": node["filled_count"],
                        "filled_count": node["filled_count"],
                        "score": score,
                        "status": "stuck_no_candidates",
                        "cell_index": None,
                        "row": None,
                        "col": None,
                        "candidate_count": 0,
                        "legal_count": 0,
                        "top_candidates": [],
                        "children": [],
                    })
                elif include_search:
                    search_truncated = True
                continue

            cell_index = min(selectable, key=lambda index: (len(selectable[index]), index))
            rankings = _rank_with_metadata(predictor, record, puzzle, cell_index)
            model_calls += 1
            nodes_expanded += 1
            current_search_event: dict[str, Any] | None = None
            if include_search and len(search_events) < max_search_events:
                top_candidates = [
                    {
                        "rank": row["rank"],
                        "value": row["value"],
                        "letter": row["letter"],
                        "probability": row["probability"],
                        "is_correct": row["is_correct"],
                        "is_legal": True,
                    }
                    for row in rankings[:5]
                ]
                current_search_event = {
                    "type": "expand",
                    "node_id": node_id,
                    "parent_id": node["parent_id"],
                    "depth": node["filled_count"],
                    "filled_count": node["filled_count"],
                    "score": score,
                    "cell_index": cell_index,
                    "row": cell_index // 9,
                    "col": cell_index % 9,
                    "candidate_count": len(rankings),
                    "legal_count": len(selectable[cell_index]),
                    "top_candidates": top_candidates,
                    "children": [],
                }
                search_events.append(current_search_event)
            elif include_search:
                search_truncated = True
            for ranking in rankings:
                value = ranking["value"]
                if value not in selectable[cell_index]:
                    illegal_predictions += 1
                    continue
                next_board = puzzle.copy()
                next_board[cell_index] = value
                next_score = score + math.log(max(ranking["probability"], 1e-12))
                child_id = next_node_id
                next_node_id += 1
                event = _event_payload(
                    record,
                    step=0,
                    node_id=child_id,
                    parent_id=node_id,
                    cell_index=cell_index,
                    board_before=puzzle,
                    board_after=next_board,
                    rankings=rankings,
                    chosen=ranking,
                    score=next_score,
                )
                nodes[child_id] = {
                    "id": child_id,
                    "parent_id": node_id,
                    "board": next_board,
                    "event": event,
                    "score": next_score,
                    "filled_count": node["filled_count"] + 1,
                }
                if current_search_event is not None:
                    current_search_event["children"].append(
                        {
                            "child_id": child_id,
                            "value": value,
                            "letter": ranking["letter"],
                            "probability": ranking["probability"],
                            "is_correct": ranking["is_correct"],
                            "score": next_score,
                        }
                    )
                if (
                    nodes[child_id]["filled_count"] > nodes[best_node_id]["filled_count"]
                    or (
                        nodes[child_id]["filled_count"] == nodes[best_node_id]["filled_count"]
                        and next_score > nodes[best_node_id]["score"]
                    )
                ):
                    best_node_id = child_id
                if next_board == solution:
                    status = "solved"
                    best_node_id = child_id
                    break
                next_frontier.append((next_score, child_id))
            if status == "solved":
                break
        if status == "solved":
            break
        if status == "max_nodes":
            break
        frontier = sorted(next_frontier, key=lambda item: item[0], reverse=True)[:beam_width]

    if nodes_expanded >= max_nodes and status != "solved":
        status = "max_nodes"

    events = _events_for_node(nodes, best_node_id)
    if len(events) > max_events:
        status = "event_limit"
        events = events[:max_events]
    for index, event in enumerate(events, start=1):
        event["step"] = index

    return events, {
        "solved": status == "solved",
        "status": status,
        "filled_count": len(events),
        "model_calls": model_calls,
        "nodes_expanded": nodes_expanded,
        "incorrect_predictions": sum(1 for event in events if not event["chosen"]["is_correct"]),
        "illegal_predictions": illegal_predictions,
        "final_board": events[-1]["board_after"] if events else initial,
        **({"search_events": search_events, "search_event_count": len(search_events), "search_events_truncated": search_truncated} if include_search else {}),
    }


def _selectable_cells(puzzle: list[int], blank_indices: list[int]) -> dict[int, set[int]]:
    return {
        index: candidates
        for index in blank_indices
        if (candidates := legal_candidates_for_puzzle(puzzle, index))
    }


def _rank_with_metadata(
    predictor: ValuePredictor,
    record: dict[str, Any],
    puzzle: list[int],
    cell_index: int,
) -> list[dict[str, Any]]:
    ranker = getattr(predictor, "rank_values", None)
    if callable(ranker):
        ranking = list(cast(Any, ranker)(record, puzzle, cell_index))
    else:
        predictions = predictor.predict_values(record, puzzle, [cell_index])
        predicted = predictions.get(cell_index)
        ranking = [(predicted, 1.0)] if predicted in VALID_VALUES else []

    solution_value = record["solution"]["cells"][cell_index]
    rows = []
    for rank, (value, probability) in enumerate(ranking, start=1):
        if value not in VALID_VALUES:
            continue
        rows.append(
            {
                "rank": rank,
                "value": int(value),
                "letter": _value_letter(record, int(value)),
                "probability": float(probability),
                "is_correct": int(value) == solution_value,
            }
        )
    return rows


def _event_payload(
    record: dict[str, Any],
    *,
    step: int,
    node_id: int,
    parent_id: int | None,
    cell_index: int,
    board_before: list[int],
    board_after: list[int],
    rankings: list[dict[str, Any]],
    chosen: dict[str, Any],
    score: float,
) -> dict[str, Any]:
    return {
        "step": step,
        "node_id": node_id,
        "parent_id": parent_id,
        "cell_index": cell_index,
        "row": cell_index // 9,
        "col": cell_index % 9,
        "box": (cell_index // 27) * 3 + (cell_index % 9) // 3,
        "board_before": board_before.copy(),
        "board_after": board_after.copy(),
        "rankings": rankings,
        "chosen": chosen,
        "correct_value": record["solution"]["cells"][cell_index],
        "correct_letter": _value_letter(record, record["solution"]["cells"][cell_index]),
        "score": score,
        "remaining_blanks": sum(1 for value in board_after if value == -1),
    }


def _events_for_node(nodes: dict[int, dict[str, Any]], node_id: int) -> list[dict[str, Any]]:
    events = []
    current_id: int | None = node_id
    while current_id is not None:
        node = nodes[current_id]
        if node["event"] is not None:
            events.append(node["event"])
        current_id = node["parent_id"]
    return list(reversed(events))


def _puzzle_payload(record: dict[str, Any]) -> dict[str, Any]:
    puzzle_cells = [-1 if value is None else value for value in record["puzzle"]["cells"]]
    solution = record["solution"]["cells"]
    word = record.get("displayWord") or record.get("word") or "WORDOKU"
    return {
        "id": record["id"],
        "difficulty": record["difficulty"],
        "word": record.get("word"),
        "display_word": word,
        "alphabet": [_value_letter(record, value) for value in range(9)],
        "given_count": record["puzzle"]["givenCount"],
        "blank_count": sum(1 for value in puzzle_cells if value == -1),
        "initial_board": puzzle_cells,
        "solution": solution,
        "givens_mask": record["puzzle"]["givensMask"],
    }


def _value_letter(record: dict[str, Any], value: int) -> str:
    alphabet = record.get("alphabet")
    if isinstance(alphabet, list) and 0 <= value < len(alphabet):
        letter = alphabet[value]
        if isinstance(letter, str) and letter:
            return letter
    word = record.get("displayWord") or record.get("word")
    if isinstance(word, str) and 0 <= value < len(word):
        return word[value]
    return str(value + 1)


def _load_tiny_predictor(model_path: str | Path) -> TinySoftmaxPredictor:
    return TinySoftmaxPredictor(model_path)


def _model_config_from_arg(value: str, *, device_name: str) -> dict[str, Any]:
    parts = value.split("=", 1)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError("model must use LABEL=PATH")
    label = parts[0].strip()
    model_path = Path(parts[1].strip())
    predictor = _predictor_for_path(model_path, device_name=device_name)
    return {
        "id": _slug(label),
        "label": label,
        "path": str(model_path),
        "family": "torch" if model_path.suffix == ".pt" else "tiny-softmax",
        "predictor": predictor,
    }


def _predictor_for_path(model_path: Path, *, device_name: str) -> ValuePredictor:
    if model_path.suffix == ".json":
        return _load_tiny_predictor(model_path)
    if model_path.suffix == ".pt":
        return load_torch_predictor(model_path, device_name=device_name)
    raise ValueError(f"unsupported model path extension: {model_path}")


def _default_model_configs(*, device_name: str) -> list[dict[str, Any]]:
    candidates = [
        (
            "tiny-softmax",
            "Tiny softmax",
            "experiments/tiny_softmax_generated_20260613_model.json",
            "tiny-softmax",
            "Dependency-free baseline.",
        ),
        (
            "mlp-original",
            "MLP original",
            "experiments/torch_mlp_generated_20260613_model.pt",
            "torch-mlp",
            "First PyTorch MLP.",
        ),
        (
            "mlp-failure",
            "MLP + failures",
            "experiments/torch_mlp_generated_20260613_failure_augmented_model.pt",
            "torch-mlp",
            "Validation-failure augmented MLP.",
        ),
        (
            "h256-champion",
            "h256 champion",
            "experiments/torch_mlp_h256_e20_failure_augmented_model.pt",
            "torch-mlp",
            "Current historical champion model.",
        ),
    ]
    configs: list[dict[str, Any]] = []
    for model_id, label, path, family, notes in candidates:
        model_path = Path(path)
        if model_path.exists():
            configs.append(
                {
                    "id": model_id,
                    "label": label,
                    "path": str(model_path),
                    "family": family,
                    "notes": notes,
                    "predictor": _predictor_for_path(model_path, device_name=device_name),
                    "strategy": "beam",
                    "temperature": 1.5 if model_id in {"mlp-failure", "h256-champion"} else 1.0,
                    "beam_width": 32 if model_id == "h256-champion" else 8,
                    "max_nodes": 8000 if model_id == "h256-champion" else 2000,
                    "max_events": 120,
                }
            )
    configs.append(
        {
            "id": "oracle-debug",
            "label": "Oracle debug",
            "family": "debug",
            "notes": "Shows the known solution path; not a trained model.",
            "predictor": OraclePredictor(),
            "strategy": "greedy",
            "temperature": 1.0,
            "beam_width": 4,
            "max_nodes": 1000,
            "max_events": 120,
        }
    )
    return configs


def _select_demo_records(
    records: list[dict[str, Any]],
    *,
    limit: int,
    puzzle_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    if puzzle_ids:
        by_id = {record["id"]: record for record in records}
        missing = [puzzle_id for puzzle_id in puzzle_ids if puzzle_id not in by_id]
        if missing:
            raise ValueError(f"puzzle id not found: {', '.join(missing)}")
        return [by_id[puzzle_id] for puzzle_id in puzzle_ids]

    selected = []
    for difficulty in ("easy", "medium", "hard"):
        match = next((record for record in records if record.get("difficulty") == difficulty), None)
        if match is not None:
            selected.append(match)
        if len(selected) >= limit:
            return selected
    for record in records:
        if record not in selected:
            selected.append(record)
        if len(selected) >= limit:
            break
    return selected


def _copy_static_assets(static_src: Path, output_dir: Path) -> None:
    for name in ("index.html", "styles.css", "app.js"):
        source = static_src / name
        if not source.exists():
            raise FileNotFoundError(f"missing simulator static asset: {source}")
        shutil.copyfile(source, output_dir / name)


def _slug(value: str) -> str:
    return "".join(character.lower() if character.isalnum() else "-" for character in value).strip("-")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a static side-by-side Wordoku simulator.")
    parser.add_argument("raw_path", nargs="?", default=DEFAULT_RAW_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--puzzle-id", action="append", default=[], help="Specific puzzle id to include")
    parser.add_argument("--model", action="append", default=[], help="Model as LABEL=PATH")
    parser.add_argument("--strategy", choices=["greedy", "beam"], default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--beam-width", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--include-oracle", action="store_true", help="Add oracle/debug trace lane")
    parser.add_argument("--oracle-only", action="store_true", help="Generate only the oracle/debug trace lane")
    args = parser.parse_args(argv)

    try:
        if args.limit < 1:
            raise ValueError("limit must be at least 1")
        records = _select_demo_records(
            list(load_jsonl(args.raw_path)),
            limit=args.limit,
            puzzle_ids=args.puzzle_id,
        )
        if args.oracle_only:
            configs = [
                {
                    "id": "oracle-debug",
                    "label": "Oracle debug",
                    "family": "debug",
                    "notes": "Known solution path.",
                    "predictor": OraclePredictor(),
                }
            ]
        elif args.model:
            configs = [_model_config_from_arg(value, device_name=args.device) for value in args.model]
            if args.include_oracle:
                configs.append(
                    {
                        "id": "oracle-debug",
                        "label": "Oracle debug",
                        "family": "debug",
                        "notes": "Known solution path.",
                        "predictor": OraclePredictor(),
                    }
                )
        else:
            configs = _default_model_configs(device_name=args.device)
        for config in configs:
            if args.strategy is not None:
                config["strategy"] = args.strategy
            if args.temperature is not None:
                config["temperature"] = args.temperature
            if args.beam_width is not None:
                config["beam_width"] = args.beam_width
            if args.max_nodes is not None:
                config["max_nodes"] = args.max_nodes
        summary = write_simulator(records, configs, args.output_dir)
    except (OSError, ValueError, ModuleNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
