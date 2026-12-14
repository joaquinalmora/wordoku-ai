import hashlib
import json

import pytest

from experiments.pruned import compare_solvers as comparison


def test_decode_preserves_zero_index_and_blanks():
    row = {"puzzle": {"cells": [0, None, 8, None]}, "solution": {"cells": [0, 3, 8, 1]}}
    assert comparison.decode(row) == ("1.9.", "1492")


def test_dit_reveals_confident_blanks_then_makes_progress_below_threshold():
    np = pytest.importorskip("numpy")
    calls = []

    class Session:
        def run(self, outputs, inputs):
            grid = inputs["board"][0].tolist()
            calls.append((grid, inputs["t"].item()))
            logits = np.zeros((1, 5, 9))
            logits[0, 0, 8] = 30  # The given must survive a conflicting prediction.
            logits[0, 1, 8] = 20
            logits[0, 2, 3] = 3
            logits[0, 3, 1] = 4
            logits[0, 4, 6] = 18
            return [logits]

    assert comparison.sudoku_dit("1....", Session()) == "19427"
    assert calls == [([1, 0, 0, 0, 0], 1), ([1, 9, 0, 0, 7], 0.5), ([1, 9, 0, 2, 7], 0.25)]


def test_score_requires_exact_answers_and_includes_misses_in_latency():
    runs = [("123", ms) for ms in range(1, 19)] + [(None, 100), ("124", 19)]
    result = comparison.score(runs, ["123"] * 20)
    assert result == dict(solved=18, rate=0.9, mean_ms=14.5, median_ms=10.5, p95_ms=19)
    assert comparison.score(runs[:-1], ["123"] * 19)["p95_ms"] == 100
    with pytest.raises(ValueError):
        comparison.score(runs[:-1], ["123"] * 20)


def test_recorded_import_checks_digest_and_converts_seconds(tmp_path):
    names = ["uniform-adaptive", "mlp-adaptive", "lcv-adaptive", "uniform-dfs8000"]
    rows = {
        name: dict(
            solved_count=i,
            solve_rate=i / 4,
            average_solve_seconds=0.002,
            median_solve_seconds=0.001,
            p95_solve_seconds=0.007,
        )
        for i, name in enumerate(names)
    }
    path = tmp_path / "test.json"
    path.write_text(json.dumps({"results": {**rows, "unrelated": {}}}))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    recorded = comparison.read_recorded(path, digest)
    assert set(recorded) == set(names)
    assert recorded["mlp-adaptive"] == dict(solved=1, rate=0.25, mean_ms=2, median_ms=1, p95_ms=7)
    path.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        comparison.read_recorded(path, digest)
