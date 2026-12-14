"""Seeded research benchmark, independent of the app exporter."""

from itertools import islice
import json
from pathlib import Path
import random

from wordoku_ai.data import load_jsonl
from wordoku_ai.search import domain, place, VALUES


def solutions(cells, rng=None):
    """Enumerate completions, stopping when the caller has seen enough."""
    board = [-1 if v is None else v for v in cells]

    def visit(domains):
        if not domains:
            yield board.copy()
            return
        i = min(domains, key=lambda j: domains[j].bit_count())
        values = list(VALUES[domains[i]])
        if rng:
            rng.shuffle(values)
        for value in values:
            board[i] = value
            yield from visit(place(domains, i, value))
        board[i] = -1

    yield from visit({i: domain(board, i) for i, v in enumerate(board) if v == -1})


def canonical(cells):
    """Also reject duplicates that merely rename the nine letters."""
    names = {}
    return bytes(9 if v is None else names.setdefault(v, len(names)) for v in cells)


def fingerprints(record):
    return record["id"], canonical(record["puzzle"]["cells"]), canonical(record["solution"]["cells"])


def generate(count, seed, excluded):
    rng = random.Random(seed)
    produced = trial = 0
    while produced < count:
        trial += 1
        solution = next(solutions([None] * 81, rng))
        cells = solution.copy()
        # Equal mix of clue targets. Stop early if no further deletion is unique.
        target = (32, 27, 23)[produced % 3]
        for index in rng.sample(range(81), 81):
            cells[index] = None
            if len(list(islice(solutions(cells), 2))) != 1:
                cells[index] = solution[index]
            if cells.count(None) == 81 - target:
                break
        mask = [int(v is not None) for v in cells]
        record = dict(
            schemaVersion="wordoku-level-v1",
            id=f"research-{seed}-{trial}",
            word=rng.choice(["CAMPFIRES", "UNEARTHLY", "DANGEROUS", "PLAYTHING"]),
            difficulty=f"target-{target}",
            generation=dict(seed=seed, trial=trial, target=target),
            puzzle=dict(cells=cells, givensMask=mask, givenCount=sum(mask)),
            solution=dict(cells=solution),
            validation=dict(unique=True),
        )
        keys = fingerprints(record)
        if excluded.intersection(keys):
            continue
        excluded.update(keys)
        produced += 1
        yield record


def write_benchmark(path, *, seed, count, sources):
    excluded = {key for source in sources for row in load_jsonl(source) for key in fingerprints(row)}
    with Path(path).open("x") as out:
        for row in generate(count, seed, excluded):
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
