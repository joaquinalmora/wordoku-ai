"""Answer-free Wordoku search. Values 0..8, blanks -1, domains as bit sets."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Protocol


class ValuePredictor(Protocol):
    def rank_values(
        self, record: dict, puzzle: list[int], cell_index: int
    ) -> list[tuple[int, float]]: ...


def _units(i):
    return i // 9, i % 9, i // 27 * 3 + i % 9 // 3


PEERS = tuple(
    tuple(j for j in range(81) if i != j and any(a == b for a, b in zip(_units(i), _units(j))))
    for i in range(81)
)
VALUES = tuple(tuple(v for v in range(9) if mask & (1 << v)) for mask in range(512))


def domain(board, index):
    mask = 511
    for j in PEERS[index]:
        if board[j] != -1:
            mask &= ~(1 << board[j])
    return mask


def legal_candidates_for_puzzle(puzzle: list[int], cell_index: int) -> set[int]:
    if not 0 <= cell_index < 81 or puzzle[cell_index] != -1:
        return set()
    return set(VALUES[domain(puzzle, cell_index)])


def place(domains, index, value):
    remaining = domains.copy()
    del remaining[index]
    bit = 1 << value
    for j in PEERS[index]:
        if j in remaining:
            remaining[j] &= ~bit
    return remaining


def _baseline(policy, domains, index):
    values = VALUES[domains[index]]
    if policy == "uniform":
        return [(v, 1 / len(values)) for v in values]
    # Fewer removals from neighbouring domains means a larger weight.
    weights = [
        (v, 1 / (1 + sum(bool(domains.get(j, 0) & (1 << v)) for j in PEERS[index]))) for v in values
    ]
    total = sum(w for _, w in weights)
    return sorted(((v, w / total) for v, w in weights), key=lambda pair: -pair[1])


def _increment(mode, rank, probability):
    if mode == "prob":
        return probability
    if mode in {"rank", "rank_penalty"}:
        return -rank
    return math.log(max(probability, 1e-12))


@dataclass(slots=True)
class Node:
    board: list[int]
    domains: dict[int, int]
    score: float
    id: int


def search(
    board: list[int],
    predictor: ValuePredictor | str = "uniform",
    *,
    puzzle_id: str = "",
    strategy="beam",
    beam_width=4,
    max_nodes=1000,
    max_steps=81,
    max_seconds=None,
    prune_contradictions=True,
    cell_selector="mrv",
    score_mode="log_prob",
    skip_forced=True,
    on_event: Callable[[dict], None] | None = None,
) -> dict[str, Any]:
    """Search until the first legal completion. DFS uses an explicit sibling stack."""
    started = time.perf_counter()
    if strategy not in {"beam", "greedy", "backtrack"}:
        raise ValueError("unknown strategy")
    if isinstance(predictor, str) and predictor not in {"uniform", "lcv"}:
        raise ValueError("unknown ranking policy")
    if cell_selector not in {"first", "max_candidates", "mrv", "top_confidence"}:
        raise ValueError("unknown cell_selector")
    if score_mode not in {"log_prob", "prob", "rank", "rank_penalty"}:
        raise ValueError("unknown score_mode")
    if min(max_steps, max_nodes, beam_width) < 1 or (max_seconds is not None and max_seconds <= 0):
        raise ValueError("search limits must be positive")
    if len(board) != 81 or any(
        v not in range(-1, 9) or (v != -1 and any(board[j] == v for j in PEERS[i]))
        for i, v in enumerate(board)
    ):
        raise ValueError("invalid givens")
    domains = {i: domain(board, i) for i, v in enumerate(board) if v == -1}
    best = Node(board, domains, 0.0, 0)
    frontier = [best]
    calls = nodes = forced = illegal = pruned = serial = 0
    branches = []
    status = "exhausted"

    def finish(reason):
        return dict(
            status=reason,
            board=best.board,
            node_id=best.id,
            filled_count=len(domains) - len(best.domains),
            model_calls=calls,
            nodes_expanded=nodes,
            forced_moves=forced,
            branches=branches,
            illegal_predictions=illegal,
            contradictions=pruned,
            solve_seconds=time.perf_counter() - started,
        )

    metadata = {"id": puzzle_id, "puzzle": {"givensMask": [int(v != -1) for v in board]}}

    def ranking(node, index):
        nonlocal calls
        mask = node.domains[index]
        if skip_forced and mask.bit_count() == 1:
            return [(mask.bit_length() - 1, 1.0)]
        if isinstance(predictor, str):
            return _baseline(predictor, node.domains, index)
        calls += 1
        return predictor.rank_values(metadata, node.board, index)

    def rejected(node, depth):
        nonlocal pruned, status
        if not prune_contradictions or 0 not in node.domains.values():
            return False
        pruned += 1
        status = "contradiction_pruned"
        if on_event:
            on_event(
                dict(
                    type="prune",
                    node_id=node.id,
                    board=node.board,
                    cell_index=next(i for i, mask in node.domains.items() if not mask),
                    step=depth,
                )
            )
        return True

    if rejected(best, 0):
        return finish(status)
    if not domains:
        return finish("complete")
    while frontier:
        children = []
        layer = [frontier.pop()] if strategy == "backtrack" else frontier
        for node in layer:
            if nodes >= max_nodes:
                return finish("max_nodes")
            if max_seconds is not None and time.perf_counter() - started >= max_seconds:
                return finish("max_seconds")
            depth = len(domains) - len(node.domains)
            if depth >= max_steps:
                return finish("max_steps")
            choices = node.domains
            if not prune_contradictions and 0 in choices.values():
                choices = {i: m for i, m in choices.items() if m}
                if not choices:
                    status = "stuck_no_candidates"
                    continue
            if cell_selector == "top_confidence":
                ranked = {i: ranking(node, i) for i in choices}
                index = max(
                    choices,
                    key=lambda i: (ranked[i][0][1] if ranked[i] else -1, choices[i].bit_count()),
                )
                ranks = ranked[index]
            else:
                if cell_selector == "first":
                    index = next(iter(choices))
                else:
                    choose = min if cell_selector == "mrv" else max
                    index = choose(choices, key=lambda i: choices[i].bit_count())
                ranks = ranking(node, index)
            nodes += 1
            options = VALUES[choices[index]]
            if len(options) == 1:
                forced += 1
            elif ranks:
                branches.append((node.board, index, ranks[0][0]))
            if on_event:
                on_event(
                    dict(
                        type="expand",
                        node_id=node.id,
                        step=depth + 1,
                        cell_index=index,
                        board=node.board,
                        ranking=ranks,
                        width=len(layer),
                        score=node.score,
                    )
                )
            for rank, (value, prob) in enumerate(ranks):
                if value not in options:
                    illegal += 1
                    status = "illegal_prediction"
                    continue
                updated = node.board.copy()
                updated[index] = value
                serial += 1
                child = Node(
                    updated,
                    place(node.domains, index, value),
                    node.score + _increment(score_mode, rank, prob),
                    serial,
                )
                if on_event:
                    on_event(
                        dict(
                            type="child",
                            node_id=serial,
                            parent_id=node.id,
                            rank=rank,
                            score=child.score,
                            board=updated,
                        )
                    )
                # A dead child cannot compete for a beam slot or become the best partial board.
                if rejected(child, depth + 1):
                    continue
                if len(child.domains) < len(best.domains):
                    best = child
                if not child.domains:
                    return finish("complete")
                children.append(child)
                if strategy == "greedy":
                    break
        if strategy == "backtrack":
            frontier.extend(reversed(children))
        else:
            children.sort(key=lambda n: -n.score)
            frontier = children[:beam_width]
            if on_event:
                on_event(
                    dict(
                        type="retain",
                        ids=[n.id for n in frontier],
                        dropped=len(children) - len(frontier),
                    )
                )
    return finish(status)
