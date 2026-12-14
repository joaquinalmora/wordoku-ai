"""REINFORCE fine-tuning of a supervised MLP policy on the solve reward.

The supervised models are trained on a per-cell classification loss. This module
fine-tunes that policy directly on the thing we care about — *solving the whole
puzzle* — with a sparse terminal reward (+1 if the completed board matches the
solution, 0 otherwise) and the REINFORCE policy-gradient estimator with a
moving-average baseline.

An episode reuses the same machinery the deployed solver uses: most-constrained
(MRV) cell selection and row/column/box legal-candidate masking. At each step the
policy samples a legal letter; the episode ends on a solved board, a contradiction
(an empty cell with no legal letter), or the step cap.

The fine-tuned checkpoint keeps ``model_type: torch_mlp`` so it drops straight
back into ``solve_eval`` / ``solve_sweep`` / the champion machinery. Scope is
deliberately modest: a working, honest policy-gradient pass, not a research
program.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

from wordoku_ai.data import load_jsonl
from wordoku_ai.split import load_examples, split_ids, source_id
from wordoku_ai.train import feature_vector_from_example, legal_candidates_from_example
from wordoku_ai.train_torch import (
    CLASS_COUNT,
    _require_torch,
    _resolve_device,
    _write_run_log,
    build_model,
)


def _board_from_record(record: dict[str, Any]) -> list[int]:
    return [-1 if value is None else int(value) for value in record["puzzle"]["cells"]]


def _example(
    record_id: str, board: list[int], givens_mask: list[int], cell_index: int
) -> dict[str, Any]:
    return {
        "puzzle_id": record_id,
        "puzzle": board,
        "givens_mask": givens_mask,
        "cell_index": cell_index,
    }


def _select_mrv_cell(
    record_id: str, board: list[int], givens_mask: list[int]
) -> tuple[int, set[int]] | None:
    """Return the most-constrained empty cell and its legal candidates.

    Returns ``None`` when the board is full. A returned empty candidate set marks
    a contradiction (the caller should end the episode with reward 0).
    """
    best: tuple[int, set[int]] | None = None
    for cell_index in range(81):
        if board[cell_index] != -1:
            continue
        candidates = legal_candidates_from_example(_example(record_id, board, givens_mask, cell_index))
        if not candidates:
            return cell_index, set()
        if best is None or len(candidates) < len(best[1]):
            best = (cell_index, candidates)
    return best


def run_episode(torch, model, record: dict[str, Any], *, sample: bool, temperature: float, device):
    """Roll out one solve attempt. Returns (solved, log_probs)."""
    board = _board_from_record(record)
    givens_mask = record["puzzle"]["givensMask"]
    solution = [int(value) for value in record["solution"]["cells"]]
    record_id = record["id"]
    log_probs = []

    for _ in range(81):
        selection = _select_mrv_cell(record_id, board, givens_mask)
        if selection is None:
            break
        cell_index, candidates = selection
        if not candidates:
            return False, log_probs

        if len(candidates) == 1:
            board[cell_index] = next(iter(candidates))
            continue
        features = torch.tensor(
            feature_vector_from_example(_example(record_id, board, givens_mask, cell_index)),
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)
        logits = model(features).squeeze(0)
        mask = torch.full((CLASS_COUNT,), float("-inf"), device=device)
        for candidate in candidates:
            mask[candidate] = 0.0
        logits = (logits + mask) / max(temperature, 1e-6)
        probabilities = torch.softmax(logits, dim=0)

        if sample:
            distribution = torch.distributions.Categorical(probs=probabilities)
            action = distribution.sample()
            log_probs.append(distribution.log_prob(action))
            choice = int(action.item())
        else:
            choice = int(torch.argmax(probabilities).item())
        board[cell_index] = choice

    solved = all(value != -1 for value in board) and board == solution
    return solved, log_probs


def greedy_solve_rate(torch, model, records: list[dict[str, Any]], *, device) -> float:
    if not records:
        return 0.0
    solved = 0
    model.eval()
    with torch.no_grad():
        for record in records:
            ok, _ = run_episode(torch, model, record, sample=False, temperature=1.0, device=device)
            solved += int(ok)
    return solved / len(records)


def _ids_from_split(splits_dir: Path, split_name: str) -> list[str]:
    examples = load_examples(splits_dir / f"{split_name}.jsonl")
    seen: dict[str, None] = {}
    for example in examples:
        seen.setdefault(source_id(example), None)
    return list(seen.keys())


def train_rl_from_records(
    records_path: str | Path,
    *,
    base_checkpoint: str | Path,
    splits_dir: str | Path,
    model_path: str | Path,
    run_log_path: str | Path | None = None,
    updates: int = 150,
    batch_puzzles: int = 24,
    learning_rate: float = 1e-4,
    temperature: float = 1.0,
    eval_every: int = 25,
    eval_puzzles: int = 100,
    device_name: str = "cpu",
    seed: int = 0,
) -> dict[str, Any]:
    """Fine-tune a supervised MLP checkpoint with REINFORCE on the solve reward."""
    torch, nn, _, _ = _require_torch()
    if updates < 1 or batch_puzzles < 1:
        raise ValueError("updates and batch_puzzles must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = _resolve_device(torch, device_name)
    splits_dir = Path(splits_dir)
    split_ids(splits_dir)
    model_path = Path(model_path)
    run_log_path = (
        Path(run_log_path)
        if run_log_path is not None
        else Path("experiments") / "runs" / f"{model_path.stem}_run.json"
    )

    checkpoint = torch.load(base_checkpoint, map_location=device)
    if checkpoint.get("model_type") != "torch_mlp":
        raise ValueError("base checkpoint model_type must be torch_mlp")
    hidden_size = int(checkpoint["hidden_size"])
    model = build_model(hidden_size=hidden_size).to(device)
    model.load_state_dict(checkpoint["state_dict"])

    records_by_id = {record["id"]: record for record in load_jsonl(records_path)}
    train_ids = [rid for rid in _ids_from_split(splits_dir, "train") if rid in records_by_id]
    val_ids = [rid for rid in _ids_from_split(splits_dir, "val") if rid in records_by_id]
    if not train_ids:
        raise ValueError("no training puzzles found for the given records/splits")
    train_records = [records_by_id[rid] for rid in train_ids]
    val_records = [records_by_id[rid] for rid in val_ids][:eval_puzzles]

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    baseline = 0.0
    reward_history: list[float] = []
    eval_history: list[dict[str, float | int]] = []

    val_solve_before = greedy_solve_rate(torch, model, val_records, device=device)
    started_at = time.perf_counter()

    for update_index in range(updates):
        model.train()
        batch = [train_records[rng.randrange(len(train_records))] for _ in range(batch_puzzles)]
        loss = torch.zeros((), device=device)
        rewards: list[float] = []
        contributing = 0
        for record in batch:
            solved, log_probs = run_episode(
                torch, model, record, sample=True, temperature=temperature, device=device
            )
            reward = 1.0 if solved else 0.0
            rewards.append(reward)
            if log_probs:
                advantage = reward - baseline
                loss = loss - advantage * torch.stack(log_probs).sum()
                contributing += 1
        mean_reward = sum(rewards) / len(rewards)
        baseline = 0.9 * baseline + 0.1 * mean_reward
        reward_history.append(mean_reward)
        if contributing:
            optimizer.zero_grad()
            (loss / contributing).backward()
            optimizer.step()

        if eval_every and (update_index + 1) % eval_every == 0:
            val_rate = greedy_solve_rate(torch, model, val_records, device=device)
            eval_history.append({"update": update_index + 1, "val_greedy_solve_rate": val_rate})
            _write_run_log(
                run_log_path,
                _summary(
                    status="running",
                    base_checkpoint=base_checkpoint,
                    model_path=model_path,
                    run_log_path=run_log_path,
                    records_path=records_path,
                    splits_dir=splits_dir,
                    updates=updates,
                    completed_updates=update_index + 1,
                    batch_puzzles=batch_puzzles,
                    learning_rate=learning_rate,
                    temperature=temperature,
                    hidden_size=hidden_size,
                    seed=seed,
                    device=device,
                    train_puzzles=len(train_records),
                    eval_puzzles=len(val_records),
                    reward_history=reward_history,
                    eval_history=eval_history,
                    val_solve_before=val_solve_before,
                    val_solve_after=val_rate,
                    total_seconds=time.perf_counter() - started_at,
                ),
            )

    val_solve_after = greedy_solve_rate(torch, model, val_records, device=device)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "torch_mlp",
            "feature_count": checkpoint.get("feature_count"),
            "class_count": CLASS_COUNT,
            "hidden_size": hidden_size,
            "state_dict": model.state_dict(),
            "rl_finetuned_from": str(base_checkpoint),
        },
        model_path,
    )
    summary = _summary(
        status="complete",
        base_checkpoint=base_checkpoint,
        model_path=model_path,
        run_log_path=run_log_path,
        records_path=records_path,
        splits_dir=splits_dir,
        updates=updates,
        completed_updates=updates,
        batch_puzzles=batch_puzzles,
        learning_rate=learning_rate,
        temperature=temperature,
        hidden_size=hidden_size,
        seed=seed,
        device=device,
        train_puzzles=len(train_records),
        eval_puzzles=len(val_records),
        reward_history=reward_history,
        eval_history=eval_history,
        val_solve_before=val_solve_before,
        val_solve_after=val_solve_after,
        total_seconds=time.perf_counter() - started_at,
    )
    _write_run_log(run_log_path, summary)
    return summary


def _summary(**kwargs) -> dict[str, Any]:
    return {
        "model_type": "torch_mlp_rl",
        "status": kwargs["status"],
        "base_checkpoint": str(kwargs["base_checkpoint"]),
        "model_path": str(kwargs["model_path"]),
        "run_log_path": str(kwargs["run_log_path"]),
        "records_path": str(kwargs["records_path"]),
        "splits_dir": str(kwargs["splits_dir"]),
        "updates": kwargs["updates"],
        "completed_updates": kwargs["completed_updates"],
        "batch_puzzles": kwargs["batch_puzzles"],
        "learning_rate": kwargs["learning_rate"],
        "temperature": kwargs["temperature"],
        "hidden_size": kwargs["hidden_size"],
        "seed": kwargs["seed"],
        "device": str(kwargs["device"]),
        "train_puzzles": kwargs["train_puzzles"],
        "eval_puzzles": kwargs["eval_puzzles"],
        "val_greedy_solve_before": kwargs["val_solve_before"],
        "val_greedy_solve_after": kwargs["val_solve_after"],
        "reward_by_update": kwargs["reward_history"],
        "eval_history": kwargs["eval_history"],
        "total_seconds": kwargs["total_seconds"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="REINFORCE fine-tune a supervised Wordoku MLP on the solve reward."
    )
    parser.add_argument("records_path")
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--splits-dir", required=True)
    parser.add_argument("--model-path", default="experiments/torch_mlp_rl_model.pt")
    parser.add_argument("--run-log-path", default=None)
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--batch-puzzles", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-puzzles", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if importlib.util.find_spec("torch") is None:
            raise ModuleNotFoundError(
                "PyTorch is not installed. Install with `python3 -m pip install -e '.[torch]'`."
            )
        summary = train_rl_from_records(
            args.records_path,
            base_checkpoint=args.base_checkpoint,
            splits_dir=args.splits_dir,
            model_path=args.model_path,
            run_log_path=args.run_log_path,
            updates=args.updates,
            batch_puzzles=args.batch_puzzles,
            learning_rate=args.learning_rate,
            temperature=args.temperature,
            eval_every=args.eval_every,
            eval_puzzles=args.eval_puzzles,
            device_name=args.device,
            seed=args.seed,
        )
    except (OSError, ValueError, ModuleNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
