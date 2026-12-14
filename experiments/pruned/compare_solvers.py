"""Compare first solutions on the released pruned boards. Run from the repo root:

    d=experiments/pruned/artifacts/comparison
    export UV_CACHE_DIR="$PWD/$d/.uv-cache"
    uv venv --python 3.13 "$d/venv"
    uv pip install --python "$d/venv/bin/python" ortools==9.14.6206 onnxruntime==1.23.2 numpy==2.5.5
    uv pip install --python "$d/venv/bin/python" torch==2.15.0 safetensors==0.6.2 datasets==4.4.1 huggingface-hub==0.36.0
    PYTHONHASHSEED=0 "$d/venv/bin/python" experiments/pruned/compare_solvers.py > /tmp/comparison.json

Requires curl, clang/clang++ and x86-64 SSE4.2 (Rosetta on Apple Silicon).
First run downloads only the required sources and weights. Later runs work offline.
"""

import hashlib
import json
import math
import platform
import runpy
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "artifacts/comparison/sources"
NORVIG_SHA = "baab9e806753818e47d7f50b5dedd4a6417276ffab9d104531a403a27c1c4cd5"
TDOKU = "af426180dc53aef89b82868e7b3fdfcf42165654"
NONET = "bd7b66ab150674565c7deff8d3ae32d588b9bfb8"
MODEL = "nonet/web/public/sudoku_dit.onnx"
TRM_REV = "30156fa12589440ab3c89ac2de1472e49335a8aa"
TRM_FILES = {
    "trm.py": "5c0c27729b29d7739225ca83d50982d7b3db195f9a5b466b1e313db0c903331e",
    "config.json": "0c9ce36f24a378c360a73cf96cfc8874ad86da600bad57a54b872f2bf5179c41",
    "model.safetensors": "78194e8e076bc6b59b0c78a4e35ec119cbff30a715c41193ca6796b2004720c4",
}
SOURCES = (
    "src/bitutil.h",
    "src/simd_vectors.h",
    "src/util.h",
    "src/util.cc",
    "src/solver_dpll_triad_simd.cc",
    "include/tdoku.h",
    "other/fast_solv_9r2/fast_solv_9r2.c",
)


def checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch, expected {digest}")
    return data


def fetch(path, url):
    target = CACHE / path
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(["curl", "-fsSL", url]))
    return target.read_bytes()


def prepare():
    raw = "https://raw.githubusercontent.com"
    checked(
        b"".join(fetch(f"tdoku/{p}", f"{raw}/t-dillon/tdoku/{TDOKU}/{p}") for p in SOURCES),
        "bc7c37a122efa88961f1c82f3922221d68d918220c6bfabc6da58bb41a0b8296",
    )
    checked(
        fetch(MODEL, f"{raw}/tchauffi/nonet/{NONET}/web/public/sudoku_dit.onnx"),
        "b539c0806738201b3536063b674c9472509ef2b9a88a82f15ed62678c7f7a19a",
    )
    source = checked(fetch("sudoku.py", "https://norvig.com/sudoku.py"), NORVIG_SHA)
    # Omit Python 2 print statements in the test, display and command-line sections.
    code = source.decode().split("def from_file")[0]
    namespace = {}
    exec(
        code.split("def test")[0]
        + code[code.index("def parse_grid") : code.index("def display")]
        + code[code.index("def solve(") :],
        namespace,
    )
    return namespace


# Time inside each process so translation startup and pipe I/O are excluded.
# Redirect the DLX solution printer to a buffer to score the actual digits.
DRIVER = r"""
#include <stdio.h>
#include <time.h>
static char answer[82];
#ifdef DLX
static int pos;
#undef putchar
#define putchar(c) (answer[pos++] = (c))
#include "tdoku/other/fast_solv_9r2/fast_solv_9r2.c"
#else
#include "tdoku/include/tdoku.h"
#endif

int main(void) {
    char board[82];
#ifdef DLX
    make_links();
    verbose = 1;
#else
    size_t guesses;
#endif
    while (scanf("%81s", board) == 1) {
        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC_RAW, &start);
#ifdef DLX
        pos = 0;
        int ok = fast_solv_9r2_solve(board, 1);
#else
        int ok = SolveSudoku(board, 1, 0, answer, &guesses);
#endif
        clock_gettime(CLOCK_MONOTONIC_RAW, &end);
        long ns = (end.tv_sec - start.tv_sec) * 1000000000L + end.tv_nsec - start.tv_nsec;
        printf("%.81s %ld\n", ok > 0 ? answer : "-", ns);
    }
}
"""


def compiled(name, boards):
    (CACHE / "driver.c").write_text(DRIVER)
    if name == "fast_solv_9r2":
        cmd = ["clang", "-DDLX", "driver.c"]
    else:
        arch = ["-arch", "x86_64"] if platform.system() == "Darwin" else []
        cmd = [
            "clang++",
            *arch,
            "-msse4.2",
            "-std=c++17",
            "-x",
            "c++",
            "driver.c",
            "tdoku/src/solver_dpll_triad_simd.cc",
            "tdoku/src/util.cc",
        ]
    executable = CACHE / f"run_{name}"
    subprocess.run([*cmd, "-O3", "-o", executable], cwd=CACHE, check=True)
    output = subprocess.check_output([executable], input="\n".join(boards), text=True)
    for line in output.splitlines():
        answer, ns = line.split()
        yield answer, int(ns) / 1e6


def cp_sat(board, cp_model):
    model = cp_model.CpModel()
    grid = [[model.new_int_var(1, 9, "") for _ in range(9)] for _ in range(9)]
    for row in grid:
        model.add_all_different(row)
    for col in zip(*grid):
        model.add_all_different(col)
    for i in range(0, 9, 3):
        for j in range(0, 9, 3):
            model.add_all_different([grid[i + r][j + c] for r in range(3) for c in range(3)])
    cells = [cell for row in grid for cell in row]
    for cell, clue in zip(cells, board):
        if clue != ".":
            model.add(cell == int(clue))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    if solver.solve(model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    return "".join(str(solver.value(cell)) for cell in cells)


def sudoku_dit(board, session):
    """Nonet's web/lib/solver.ts confidence decoder, model card threshold 0.999."""
    import numpy as np

    grid = np.array([int(c) for c in board.replace(".", "0")], dtype=np.int64)
    blanks = np.count_nonzero(grid == 0)
    while (mask := np.flatnonzero(grid == 0)).size:
        t = np.array([mask.size / blanks], dtype=np.float32)
        logits = session.run(["logits"], {"board": grid[None], "t": t})[0][0, mask].astype(float)
        confidence = 1 / np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)
        reveal = confidence >= 0.999
        reveal[confidence.argmax()] = True
        grid[mask[reveal]] = logits[reveal].argmax(axis=1) + 1
    return "".join(map(str, grid))


def timed(solve, boards):
    for board in boards:
        start = time.perf_counter_ns()
        answer = solve(board)
        yield answer, (time.perf_counter_ns() - start) / 1e6


def score(runs, keys):
    times = []
    solved = 0
    for (answer, ms), key in zip(runs, keys, strict=True):
        solved += answer == key
        times.append(ms)
    return dict(
        solved=solved,
        rate=solved / len(keys),
        mean_ms=statistics.mean(times),
        median_ms=statistics.median(times),
        p95_ms=sorted(times)[math.ceil(0.95 * len(times)) - 1],
    )


def decode(row):
    board = "".join("." if c is None else str(c + 1) for c in row["puzzle"]["cells"])
    key = "".join(str(c + 1) for c in row["solution"]["cells"])
    return board, key


def read_benchmark():
    receipt = json.loads((ROOT / "receipt.json").read_text())
    manifest = json.loads(checked((ROOT / "manifest.json").read_bytes(), receipt["manifest"]["sha256"]))
    data = checked((ROOT / "data/benchmark.jsonl").read_bytes(), manifest["test_data"]["sha256"])
    boards, keys = zip(*(decode(json.loads(line)) for line in data.splitlines()))
    return boards, keys, manifest["test_data"], receipt["test"]


def read_recorded(path, digest):
    prior = json.loads(checked(path.read_bytes(), digest))
    recorded = {}
    for name in ("uniform-adaptive", "mlp-adaptive", "lcv-adaptive", "uniform-dfs8000"):
        row = prior["results"][name]
        recorded[name] = dict(
            solved=row["solved_count"],
            rate=row["solve_rate"],
            mean_ms=row["average_solve_seconds"] * 1000,
            median_ms=row["median_solve_seconds"] * 1000,
            p95_ms=row["p95_solve_seconds"] * 1000,
        )

    return recorded


def load_trm():
    import torch

    url = f"https://huggingface.co/jgalego/trm-sudoku-extreme/resolve/{TRM_REV}"
    for name, digest in TRM_FILES.items():
        checked(fetch(f"trm/{name}", f"{url}/{name}"), digest)
    torch.set_num_threads(1)
    folder = CACHE / "trm"
    loader = runpy.run_path(str(folder / "trm.py"))
    model = loader["load"](folder, device="cpu")
    return lambda board: loader["solve_grids"](model, [board])[0]


def main():
    import numpy as np
    import onnxruntime as ort
    import ortools
    import torch
    from ortools.sat.python import cp_model

    boards, keys, benchmark, recorded_source = read_benchmark()
    recorded = read_recorded(ROOT / "test.json", recorded_source["sha256"])
    module = prepare()

    def norvig(board):
        values = module["solve"](board)
        return "".join(values[s] for s in module["squares"]) if values else None

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(CACHE / MODEL), options, providers=["CPUExecutionProvider"])
    local = {name: score(compiled(name, boards), keys) for name in ("fast_solv_9r2", "tdoku")}
    for name, solve in [
        ("norvig", norvig),
        ("cp_sat", lambda b: cp_sat(b, cp_model)),
        ("sudoku_dit", lambda b: sudoku_dit(b, session)),
    ]:
        local[name] = score(timed(solve, boards), keys)
    local["trm"] = score(timed(load_trm(), boards), keys)
    print(
        json.dumps(
            dict(
                puzzles=len(keys),
                benchmark=benchmark,
                recorded_source=recorded_source,
                platform=platform.platform(),
                python=platform.python_version(),
                versions=dict(
                    tdoku_and_dlx=TDOKU,
                    norvig_sha256=NORVIG_SHA,
                    nonet=NONET,
                    trm=TRM_REV,
                    torch=torch.__version__,
                    ortools=ortools.__version__,
                    clang=subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
                    onnxruntime=ort.__version__,
                    numpy=np.__version__,
                ),
                protocol="CPU, single worker, one board per call, exact reference match, all attempts timed, nearest-rank p95",
                tdoku_arch="x86_64 SSE4.2",
                local=local,
                recorded=recorded,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
