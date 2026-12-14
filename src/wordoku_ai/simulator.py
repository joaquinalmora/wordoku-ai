"""Generate replayable Wordoku model-solver traces for the visual simulator."""

from __future__ import annotations

import argparse
from collections import deque
import gzip
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

from wordoku_ai.data import load_jsonl
from wordoku_ai.benchmark import MANIFEST, check_replay_sources, load_manifest, read, verified
from wordoku_ai.champion import demo_configs
from wordoku_ai.solve_eval import evaluate_record
from wordoku_ai.solve_eval import ValuePredictor, load_torch_predictor
from wordoku_ai.solve_sweep import TemperatureScaledPredictor
from wordoku_ai.train import (
    TinySoftmaxClassifier,
    active_feature_indices_from_example,
    legal_candidates_from_example,
)


DEFAULT_OUTPUT_DIR = "experiments/simulator"
DEFAULT_STATIC_SRC = Path(__file__).resolve().parents[2] / "simulator_static"


class TinySoftmaxPredictor:
    """Value predictor backed by the dependency-free tiny softmax JSON model."""

    def __init__(self, model_path: str | Path) -> None:
        payload = json.loads(Path(model_path).read_text(encoding="utf-8"))
        self.model = TinySoftmaxClassifier.from_dict(payload)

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
        probabilities = self.model.predict_proba_from_indices(
            active_feature_indices_from_example(example)
        )
        total = sum(probabilities[c] for c in candidates)
        return sorted(
            ((candidate, float(probabilities[candidate]) / total) for candidate in candidates),
            key=lambda item: (-item[1], item[0]),
        )


def trace_record(
    record,
    predictor,
    *,
    model_label,
    strategy="greedy",
    temperature=1.0,
    beam_width=4,
    max_nodes=1000,
    max_steps=81,
    max_events=120,
    include_search=False,
    max_search_events=500,
    sample_each_attempt=False,
    prune_contradictions=True,
    adaptive_attempts=None,
    cell_selector="mrv",
    score_mode="log_prob",
):
    """Replay the evaluator's actual decisions. Annotate correctness after termination."""
    if min(max_events, max_search_events) < 1:
        raise ValueError("trace limits must be positive")
    if temperature != 1.0:
        if isinstance(predictor, str):
            raise ValueError("temperature requires a model")
        predictor = TemperatureScaledPredictor(predictor, temperature=temperature)
    frames = []
    parents = {}
    layer = []
    seen = 0
    attempt = sequence = 0
    tail = deque(maxlen=max_search_events // 2)
    current = None

    def capture(event):
        nonlocal attempt, current, seen, sequence
        kind = event["type"]
        if kind == "attempt":
            parents.clear()
            layer.clear()
            frames.extend(tail)
            tail.clear()
            sequence = 0
            attempt = event["attempt"]
        elif kind in ("expand", "prune"):
            frame = dict(event, attempt=attempt, children=[], rejected=[])
            if kind == "expand":
                current = frame
            elif event["node_id"]:
                current["rejected"].append(event["node_id"])
            if include_search:
                seen += 1
                sequence += 1
                if sample_each_attempt:
                    frame["sequence"] = sequence
                    if sequence <= max_search_events - tail.maxlen:
                        frames.append(frame)
                    else:
                        tail.append(frame)
                elif len(frames) < max_search_events:
                    frames.append(frame)
                else:
                    return
                if kind == "expand":
                    layer.append(frame)
        elif kind == "child":
            parents[event["node_id"]] = current, event
            current["children"].append(event["node_id"])
        elif kind == "retain":
            kept = set(event["ids"])
            for frame in layer:
                frame["kept"] = [i for i in frame["children"] if i in kept]
                frame["dropped"] = (
                    len(frame["children"]) - len(frame["kept"]) - len(frame["rejected"])
                )
            layer.clear()

    result = evaluate_record(
        record,
        predictor,
        strategy=strategy,
        beam_width=beam_width,
        max_nodes=max_nodes,
        max_steps=max_steps,
        prune_contradictions=prune_contradictions,
        adaptive_attempts=adaptive_attempts,
        cell_selector=cell_selector,
        score_mode=score_mode,
        on_event=capture,
    )

    def annotate(frame):
        index = frame["cell_index"]
        answer = record["solution"]["cells"][index]
        return [
            dict(
                rank=i + 1,
                value=v,
                letter=_value_letter(record, v),
                probability=p,
                is_correct=v == answer,
            )
            for i, (v, p) in enumerate(frame.get("ranking", []))
        ]

    events = []
    node = result.pop("node_id")
    while node:
        frame, child = parents[node]
        ranks = annotate(frame)
        events.append(
            _event_payload(
                record,
                step=frame["step"],
                node_id=node,
                parent_id=child["parent_id"],
                cell_index=frame["cell_index"],
                board_before=frame["board"],
                board_after=child["board"],
                rankings=ranks,
                chosen=ranks[child["rank"]],
                score=child["score"],
            )
        )
        node = child["parent_id"]
    events.reverse()
    frames.extend(tail)
    for frame in frames:
        frame["row"], frame["col"] = divmod(frame["cell_index"], 9)
        frame["top_candidates"] = annotate(frame)
        frame.pop("ranking", None)
    result.update(
        final_board=result.pop("board"),
        search_event_count=len(frames),
        search_events_truncated=seen > len(frames),
        path_truncated=len(events) > max_events,
    )
    return dict(
        trace_type="wordoku_solver_trace",
        model_label=model_label,
        strategy=strategy,
        temperature=temperature,
        beam_width=result["beam_width"],
        max_nodes=result["max_nodes"],
        puzzle=_puzzle_payload(record),
        summary=result,
        events=events[:max_events],
        **({"search_events": frames} if include_search else {}),
    )


def build_simulator_payload(
    records: list[dict[str, Any]], model_configs: list[dict[str, Any]]
) -> dict[str, Any]:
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
                include_search=True,
                max_search_events=config.get("max_search_events", 500),
                max_steps=config.get("max_steps", 81),
                adaptive_attempts=config.get("adaptive_attempts"),
                cell_selector=config.get("cell_selector", "mrv"),
                score_mode=config.get("score_mode", "log_prob"),
                prune_contradictions=config.get("prune_contradictions", True),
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
        return TinySoftmaxPredictor(model_path)
    if model_path.suffix == ".pt":
        return load_torch_predictor(model_path, device_name=device_name)
    raise ValueError(f"unsupported model path extension: {model_path}")


def frozen_models(manifest):
    names = ["uniform-adaptive", "mlp-adaptive", "lcv-adaptive", "uniform-dfs8000"]
    labels = ["Uniform legal", "Neural policy", "Least constraining", "Backtracking"]
    model = load_torch_predictor(verified(manifest["checkpoint"]), device_name="cpu")
    return [
        dict(
            id=spec["name"],
            label=label,
            max_search_events=16000,
            temperature=manifest["temperature"],
            predictor=model if spec["policy"] == "mlp" else spec["policy"],
            **spec["settings"],
        )
        for spec, label in zip(demo_configs(manifest, names), labels)
    ]


def replay_examples(manifest):
    """Lead with short, successful retries from validation, then the demo boards."""
    validation = read(verified(manifest["validation"]))
    puzzles = {r["id"]: r for r in load_jsonl(verified(manifest["validation_data"]))}
    examples = {}
    for policy in ("uniform", manifest["selected"]):
        result = validation["results"][policy + "-adaptive"]
        # Archived runs contain aggregate results only.
        if "records_file" not in result:
            continue
        with gzip.open(verified(result["records_file"]), "rt") as rows:
            retries = (
                r for r in map(json.loads, rows) if r["solved"] and len(r["adaptive_attempts"]) > 1
            )
            shortest = min(retries, key=lambda r: r["nodes_expanded"], default=None)
        if shortest:
            key = shortest["id"]
            examples[key] = puzzles[key]
    for record in load_jsonl(verified(manifest["demo"])):
        examples[record["id"]] = record
    return list(examples.values())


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
    return "".join(character.lower() if character.isalnum() else "-" for character in value).strip(
        "-"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a static side-by-side Wordoku simulator."
    )
    parser.add_argument("raw_path", nargs="?")
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--baseline", choices=["uniform", "lcv"], action="append", default=[])
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument(
        "--puzzle-id", action="append", default=[], help="Specific puzzle id to include"
    )
    parser.add_argument("--model", action="append", default=[], help="Model as LABEL=PATH")
    parser.add_argument("--strategy", choices=["greedy", "beam", "backtrack"], default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--beam-width", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    args = parser.parse_args(argv)

    try:
        if args.limit < 1:
            raise ValueError("limit must be at least 1")
        manifest = (
            load_manifest(args.manifest)
            if not args.raw_path or not (args.model or args.baseline)
            else None
        )
        if manifest is not None:
            check_replay_sources(manifest)
        if args.raw_path:
            available = list(load_jsonl(args.raw_path))
        elif args.puzzle_id:
            available = list(load_jsonl(verified(manifest["validation_data"])))
        elif args.model or args.baseline:
            available = list(load_jsonl(verified(manifest["demo"])))
        else:
            available = replay_examples(manifest)
        records = _select_demo_records(
            available,
            limit=args.limit,
            puzzle_ids=args.puzzle_id,
        )
        configs = [_model_config_from_arg(value, device_name=args.device) for value in args.model]
        configs.extend(
            dict(id=name, label=name, predictor=name, strategy="beam") for name in args.baseline
        )
        if not configs:
            if any(
                v is not None
                for v in (args.strategy, args.temperature, args.beam_width, args.max_nodes)
            ):
                raise ValueError("override search settings only for explicit models or baselines")
            configs = frozen_models(manifest)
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
