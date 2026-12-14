import json
from io import BytesIO
from pathlib import Path
from http.client import HTTPResponse
from urllib.parse import urlsplit
import sys
from http.server import ThreadingHTTPServer
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from wordoku_ai.lab import (
    JobManager,
    build_head_to_head_commands,
    build_training_commands,
    compare_arena,
    discover_arena_puzzles,
    discover_model_differences,
    discover_model_registry,
    discover_sweeps,
    make_handler,
    _label_from_path,
    _run_commands,
)


def start_server(handler,monkeypatch):
    """Use real HTTP messages in memory when the host forbids loopback binds."""
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    except PermissionError:
        class Stream:
            def __init__(self,data):
                self.data = data
                self.output = BytesIO()

            def makefile(self,*args):
                return BytesIO(self.data)

            def sendall(self,data):
                self.output.write(data)

        def request(req,timeout):
            body=req.data or b""
            url=urlsplit(req.full_url)
            target=url.path+("?"+url.query if url.query else "")
            headers=dict(req.header_items(), Host=url.netloc)
            headers["Content-Length"]=str(len(body))
            head=[f"{req.get_method()} {target} HTTP/1.0",*(f"{k}: {v}" for k,v in headers.items()),"",""]
            wire=Stream("\r\n".join(head).encode()+body)
            handler(wire,("127.0.0.1",0),None)
            response=HTTPResponse(Stream(wire.output.getvalue()))
            response.begin()
            if response.status>=400:
                raise HTTPError(req.full_url,response.status,response.reason,response.headers,response)
            return response
        monkeypatch.setattr(sys.modules[__name__],"urlopen",request)
        return "http://127.0.0.1",lambda: None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def close():
        server.shutdown()
        server.server_close()
    return f"http://127.0.0.1:{server.server_port}",close


def test_replay_in_lab_and_manifest_result(monkeypatch):
    from wordoku_ai.lab import latest_champion
    from wordoku_ai.benchmark import MANIFEST, read
    handler=make_handler(runs_dir="experiments/runs",experiments_dir="experiments",lab_token="test-token")
    url,close=start_server(handler,monkeypatch)
    try:
        assert "/replay/index.html" in _get_text(url+"/")
        assert "simulator-data.js" in _get_text(url+"/replay/index.html")
        assert _get_text(url+"/replay/app.js") == Path("simulator_static/app.js").read_text()
        _expect_get_http_error(url+"/replay/manifest.json",code=404)
        pinned=latest_champion("experiments")
        assert pinned["solved_count"]==read(MANIFEST.with_name("test.json"))["results"]["mlp-adaptive"]["solved_count"]
    finally:
        close()


def test_discover_model_registry_merges_runs_champions_and_checkpoints(tmp_path):
    experiments_dir = tmp_path / "experiments"
    runs_dir = experiments_dir / "runs"
    runs_dir.mkdir(parents=True)
    (experiments_dir / "candidate_model.pt").write_bytes(b"checkpoint")
    (runs_dir / "candidate.json").write_text(
        json.dumps(
            {
                "model_type": "torch_mlp",
                "status": "complete",
                "completed_epochs": 4,
                "epochs": 5,
                "model_path": "experiments/candidate_model.pt",
                "best_val_accuracy": 0.52,
                "best_val_mrr": 0.74,
                "ranking_weight": 0.2,
                "checkpoint_metric": "val_mrr",
                "accuracy": {"test": 0.49},
            }
        ),
        encoding="utf-8",
    )
    (experiments_dir / "champion_local.json").write_text(
        json.dumps(
            {
                "champion_type": "wordoku_solver_champion",
                "model": {"path": "experiments/candidate_model.pt"},
                "solver": {"beam_width": 16, "max_nodes": 4000, "temperature": 1.0},
                "dataset": {"raw_path": "data/raw/sample.jsonl", "ids_from_examples": "splits/test.jsonl"},
                "result": {"solved_count": 9, "record_count": 10, "solve_rate": 0.9},
            }
        ),
        encoding="utf-8",
    )

    models = discover_model_registry(runs_dir, experiments_dir)

    assert len(models) == 1
    model = models[0]
    assert model["model_path"] == "experiments/candidate_model.pt"
    assert model["model_exists"] is True
    assert model["best_val_accuracy"] == 0.52
    assert model["best_val_mrr"] == 0.74
    assert model["test_accuracy"] == 0.49
    assert model["ranking_weight"] == 0.2
    assert model["checkpoint_metric"] == "val_mrr"
    assert model["completed_epochs"] == 4
    assert model["champion_solve_rate"] == 0.9
    assert {source["type"] for source in model["sources"]} == {"training_run", "champion", "checkpoint"}


def test_model_labels_are_readable_for_selectors() -> None:
    assert (
        _label_from_path("experiments/torch_mlp_h256_e20_rank005_production_20260614_model.pt")
        == "Rank 0.05 · h256 · prod 2026-06-14"
    )
    assert _label_from_path("experiments/torch_mlp_h256_e20_failure_augmented_model.pt") == "Failure-aug · h256"


def test_discover_sweeps_exposes_best_result(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    (runs_dir / "sweep.json").write_text(
        json.dumps(
            {
                "sweep_type": "solve_strategy_sweep",
                "model_path": "experiments/model.pt",
                "temperature": 1.5,
                "record_count": 20,
                "configs": [{"name": "beam4"}, {"name": "beam8"}],
                "results": [
                    {"name": "beam4", "solve_rate": 0.7, "solved_count": 14, "record_count": 20},
                    {"name": "beam8", "solve_rate": 0.85, "solved_count": 17, "record_count": 20},
                ],
            }
        ),
        encoding="utf-8",
    )

    sweeps = discover_sweeps(runs_dir)

    assert len(sweeps) == 1
    assert sweeps[0]["best_result"]["name"] == "beam8"
    assert sweeps[0]["best_result"]["solve_rate"] == 0.85


def test_discover_model_differences_uses_reports(tmp_path):
    experiments_dir = tmp_path / "experiments"
    runs_dir = experiments_dir / "runs"
    runs_dir.mkdir(parents=True)
    champion = experiments_dir / "champion_20260614.json"
    champion.write_text(
        json.dumps({"champion_type": "wordoku_solver_champion", "model": {"path": "experiments/champion.pt"}, "solver": {"beam_width": 32}, "result": {"solved_count": 2, "record_count": 3, "solve_rate": 0.666}}),
        encoding="utf-8",
    )
    (runs_dir / "champion_report.json").write_text(json.dumps({"records": [{"id": "p1", "status": "solved"}, {"id": "p2", "status": "solved"}, {"id": "p3", "status": "failed"}]}), encoding="utf-8")
    (runs_dir / "rank0_20.json").write_text(json.dumps({"sweep_type": "solve_strategy_sweep", "model_path": "experiments/rank0_20.pt", "results": [{"solved_count": 3, "record_count": 3, "solve_rate": 1.0}], "report_path": "experiments/runs/rank0_20_report.json"}), encoding="utf-8")
    (experiments_dir / "runs" / "rank0_20_report.json").write_text(json.dumps({"records": [{"id": "p1", "status": "solved"}, {"id": "p2", "status": "solved"}, {"id": "p3", "status": "solved"}]}), encoding="utf-8")

    diff = discover_model_differences(runs_dir, experiments_dir, tmp_path)

    assert diff["baseline"]["model_path"] == "experiments/champion.pt"
    assert diff["challengers"][0]["helps_baseline_count"] >= 1
    assert diff["union_gain_over_baseline"] >= 1
    assert diff["interesting_puzzles"]["baseline_misses_helped"]


def test_discover_arena_puzzles_filters_and_caps(tmp_path):
    _write_arena_raw(tmp_path)

    puzzles = discover_arena_puzzles("data/raw/arena.jsonl", project_root=tmp_path, limit=2, difficulty="easy")

    assert [puzzle["id"] for puzzle in puzzles] == ["puzzle-a", "puzzle-c"]
    assert puzzles[0]["display_word"] == "WORDPLAYS"
    assert puzzles[0]["given_count"] == 80
    assert puzzles[0]["blank_count"] == 1
    assert puzzles[0]["source_index"] == 0

    try:
        discover_arena_puzzles(str(tmp_path.parent / "outside.jsonl"), project_root=tmp_path, limit=1)
    except ValueError as error:
        assert "project root" in str(error)
    else:  # pragma: no cover
        raise AssertionError("expected project-root path validation")

    try:
        discover_arena_puzzles("data/raw/arena.jsonl", project_root=tmp_path, limit=501)
    except ValueError as error:
        assert "at most 500" in str(error)
    else:  # pragma: no cover
        raise AssertionError("expected limit cap validation")


def test_compare_arena_uses_existing_trace_api_with_seeded_random(tmp_path, monkeypatch):
    _write_arena_raw(tmp_path)
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()
    (experiments_dir / "a.pt").write_bytes(b"a")
    (experiments_dir / "b.pt").write_bytes(b"b")
    seen = []

    def fake_predictor(model_path, *, device_name):
        return {"path": str(model_path), "device": device_name}

    def fake_trace(record, predictor, *, model_label, strategy, temperature, beam_width, max_nodes, max_steps, max_events, **kwargs):
        seen.append((record["id"], predictor["device"], model_label, strategy, beam_width, max_nodes, max_steps, max_events))
        initial = [-1 if value is None else value for value in record["puzzle"]["cells"]]
        after = initial.copy()
        after[80] = record["solution"]["cells"][80]
        return {
            "model_label": model_label,
            "strategy": strategy,
            "puzzle": {
                "id": record["id"],
                "display_word": record["displayWord"],
                "difficulty": record["difficulty"],
                "alphabet": list(record["displayWord"]),
                "given_count": record["puzzle"]["givenCount"],
                "blank_count": 1,
                "initial_board": initial,
                "solution": record["solution"]["cells"],
                "givens_mask": record["puzzle"]["givensMask"],
            },
            "summary": {"status": "solved", "solved": True, "model_calls": 1, "nodes_expanded": 1},
            "events": [
                {
                    "step": 1,
                    "cell_index": 80,
                    "row": 8,
                    "col": 8,
                    "board_before": initial,
                    "board_after": after,
                    "rankings": [{"rank": 1, "value": 8, "letter": "S", "probability": 0.9, "is_correct": True}],
                    "chosen": {"value": 8, "letter": "S", "probability": 0.9, "is_correct": True},
                    "correct_letter": "S",
                    "remaining_blanks": 0,
                }
            ],
        }

    monkeypatch.setattr("wordoku_ai.lab._predictor_for_arena_model", fake_predictor)
    monkeypatch.setattr("wordoku_ai.lab.trace_record", fake_trace)

    payload = compare_arena(
        {
            "raw_path": "data/raw/arena.jsonl",
            "random": True,
            "seed": 3,
            "difficulty": "easy",
            "model_a_path": "experiments/a.pt",
            "model_b_path": "experiments/b.pt",
            "model_a_label": "Alpha",
            "model_b_label": "Beta",
            "strategy": "beam",
            "beam_width": 4,
            "max_nodes": 100,
            "max_steps": 12,
            "max_events": 12,
            "device": "cpu",
        },
        project_root=tmp_path,
    )

    assert payload["payload_type"] == "wordoku_arena_compare"
    assert payload["puzzle"]["difficulty"] == "easy"
    assert [run["model"]["label"] for run in payload["runs"]] == ["Alpha", "Beta"]
    assert payload["runs"][0]["trace"]["events"][0]["cell_index"] == 80
    assert len(seen) == 2
    assert all(call[3:] == ("beam", 4, 100, 12, 12) for call in seen)


def test_arena_endpoints_list_puzzles_and_compare_with_token(tmp_path, monkeypatch):
    _write_arena_raw(tmp_path)
    experiments_dir = tmp_path / "experiments"
    runs_dir = experiments_dir / "runs"
    runs_dir.mkdir(parents=True)
    (experiments_dir / "a.pt").write_bytes(b"a")
    (experiments_dir / "b.pt").write_bytes(b"b")

    monkeypatch.setattr("wordoku_ai.lab._predictor_for_arena_model", lambda *args, **kwargs: "uniform")
    manager = JobManager(runs_dir, project_root=tmp_path, autostart=False)
    handler = make_handler(runs_dir=runs_dir, experiments_dir=experiments_dir, job_manager=manager, lab_token="test-token")
    base_url,close=start_server(handler,monkeypatch)
    try:
        puzzles = _get_json(f"{base_url}/api/arena/puzzles?raw_path=data/raw/arena.jsonl&limit=2", token="test-token")
        assert [puzzle["id"] for puzzle in puzzles["puzzles"]] == ["puzzle-a", "puzzle-b"]
        disagreements = _get_json(f"{base_url}/api/arena/puzzles?raw_path=data/raw/arena.jsonl&mode=disagreements&limit=2", token="test-token")
        assert disagreements["puzzles"] == []
        diff = _get_json(f"{base_url}/api/differences")
        assert "baseline" in diff

        _expect_get_http_error(f"{base_url}/api/arena/puzzles?raw_path=data/raw/arena.jsonl&limit=1", code=403)

        arena = _post_json(
            f"{base_url}/api/arena/compare",
            {
                "raw_path": "data/raw/arena.jsonl",
                "puzzle_index": 0,
                "model_a_path": "experiments/a.pt",
                "model_b_path": "experiments/b.pt",
            },
            token="test-token",
        )["arena"]
        assert arena["puzzle"]["id"] == "puzzle-a"
        assert len(arena["runs"]) == 2
        assert arena["runs"][0]["trace"]["search_events"]
        assert arena["runs"][0]["trace"]["summary"]["search_event_count"] == len(arena["runs"][0]["trace"]["search_events"])

        _expect_http_error(
            f"{base_url}/api/arena/compare",
            {"raw_path": "data/raw/arena.jsonl"},
            code=403,
        )
    finally:
        close()


def test_arena_compare_concurrency_gate(tmp_path, monkeypatch):
    _write_arena_raw(tmp_path)
    experiments_dir = tmp_path / "experiments"
    runs_dir = experiments_dir / "runs"
    runs_dir.mkdir(parents=True)
    (experiments_dir / "a.pt").write_bytes(b"a")
    (experiments_dir / "b.pt").write_bytes(b"b")

    gate = threading.Event()
    entered = threading.Event()
    first_errors = []

    def slow_trace(*args, **kwargs):
        entered.set()
        gate.wait(timeout=1)
        return {"puzzle": {"id": "puzzle-a", "display_word": "WORDPLAYS", "difficulty": "easy", "alphabet": list("WORDPLAYS"), "given_count": 80, "blank_count": 1, "initial_board": [-1] * 81, "solution": [0] * 81, "givens_mask": [0] * 81}, "summary": {"status": "ok", "solved": False}, "events": []}

    monkeypatch.setattr("wordoku_ai.lab._predictor_for_arena_model", lambda *args, **kwargs: object())
    monkeypatch.setattr("wordoku_ai.lab.trace_record", slow_trace)
    manager = JobManager(runs_dir, project_root=tmp_path, autostart=False)
    handler = make_handler(runs_dir=runs_dir, experiments_dir=experiments_dir, job_manager=manager, lab_token="test-token", project_root=tmp_path)
    base_url,close=start_server(handler,monkeypatch)
    def run_first_compare():
        try:
            _post_json(f"{base_url}/api/arena/compare", {"raw_path": "data/raw/arena.jsonl", "puzzle_index": 0, "model_a_path": "experiments/a.pt", "model_b_path": "experiments/b.pt"}, token="test-token")
        except Exception as error:  # pragma: no cover - surfaced below
            first_errors.append(error)

    try:
        first = threading.Thread(target=run_first_compare)
        first.start()
        assert entered.wait(timeout=2)
        try:
            _expect_http_error(
                f"{base_url}/api/arena/compare",
                {"raw_path": "data/raw/arena.jsonl", "puzzle_index": 0, "model_a_path": "experiments/a.pt", "model_b_path": "experiments/b.pt"},
                code=409,
                token="test-token",
            )
        finally:
            gate.set()
            first.join(timeout=2)
            assert not first_errors
    finally:
        close()


def test_head_to_head_command_construction_uses_same_records(tmp_path):
    commands = build_head_to_head_commands(
        {
            "model_a_path": "experiments/a.pt",
            "model_b_path": "experiments/b.pt",
            "raw_path": "data/raw/sample_levels.jsonl",
            "ids_from_examples": "data/processed/splits/val.jsonl",
            "beam_width": "12",
            "max_nodes": "3000",
            "temperature": "1.5",
            "limit": "10",
            "device": "cpu",
        },
        tmp_path / "runs",
        "job-1",
    )

    assert len(commands) == 2
    for command in commands:
        cmd = command["cmd"]
        assert cmd[:3][-2:] == ["-m", "wordoku_ai.solve_sweep"]
        assert "data/raw/sample_levels.jsonl" in cmd
        assert [cmd[cmd.index("--config") + 1], cmd[cmd.index("--temperature") + 1]] == ["beam:12:3000", "1.5"]
        assert cmd[cmd.index("--ids-from-examples") + 1] == "data/processed/splits/val.jsonl"
        assert cmd[cmd.index("--limit") + 1] == "10"
        assert "--no-progress" in cmd
        assert "--prune-contradictions" in cmd
        assert str(tmp_path / "runs" / "lab" / "job-1") in command["output_path"]


def test_training_command_construction_keeps_outputs_in_lab_dir(tmp_path):
    commands = build_training_commands(
        {
            "splits_dir": "data/processed/splits",
            "epochs": "3",
            "batch_size": "64",
            "learning_rate": "0.002",
            "ranking_weight": "0.1",
            "checkpoint_metric": "val_mrr",
            "output_prefix": "candidate one",
            "device": "cpu",
        },
        tmp_path / "runs",
        "job-2",
    )

    cmd = commands[0]["cmd"]
    assert cmd[:3][-2:] == ["-m", "wordoku_ai.train_torch"]
    assert cmd[cmd.index("--hidden-size") + 1] == "256"
    assert cmd[cmd.index("--epochs") + 1] == "3"
    assert cmd[cmd.index("--checkpoint-metric") + 1] == "val_mrr"
    assert "candidate_one_model.pt" in commands[0]["model_path"]
    assert str(tmp_path / "runs" / "lab" / "job-2") in commands[0]["run_log_path"]


def test_lab_endpoints_return_json_and_register_jobs(tmp_path,monkeypatch):
    experiments_dir = tmp_path / "experiments"
    runs_dir = experiments_dir / "runs"
    runs_dir.mkdir(parents=True)
    (runs_dir / "run.json").write_text(
        json.dumps({"model_path": "experiments/model.pt", "status": "complete", "best_val_accuracy": 0.5}),
        encoding="utf-8",
    )
    manager = JobManager(runs_dir, autostart=False)
    handler = make_handler(runs_dir=runs_dir, experiments_dir=experiments_dir, job_manager=manager, lab_token="test-token")
    base_url,close=start_server(handler,monkeypatch)
    try:
        models = _get_json(f"{base_url}/api/models")
        assert models["models"][0]["best_val_accuracy"] == 0.5

        index_html = _get_text(f"{base_url}/")
        assert 'window.WORDOKU_LAB_TOKEN = "test-token"' in index_html

        job = _post_json(
            f"{base_url}/api/train",
            {"splits_dir": "data/processed/splits", "epochs": 1, "output_prefix": "smoke"},
            token="test-token",
        )["job"]
        assert job["kind"] == "training"
        assert job["status"] == "queued"

        jobs = _get_json(f"{base_url}/api/jobs")
        assert jobs["jobs"][0]["id"] == job["id"]

        try:
            _post_json(
                f"{base_url}/api/head-to-head",
                {
                    "model_a_path": "a.pt",
                    "model_b_path": "b.pt",
                    "raw_path": "raw.jsonl",
                },
                token="test-token",
            )
        except HTTPError as error:
            assert error.code == 409
        else:  # pragma: no cover
            raise AssertionError("expected a busy response")
    finally:
        close()


def test_lab_post_security_and_validation(tmp_path,monkeypatch):
    experiments_dir = tmp_path / "experiments"
    runs_dir = experiments_dir / "runs"
    runs_dir.mkdir(parents=True)
    manager = JobManager(runs_dir, autostart=False)
    handler = make_handler(runs_dir=runs_dir, experiments_dir=experiments_dir, job_manager=manager, lab_token="test-token")
    base_url,close=start_server(handler,monkeypatch)
    try:
        _expect_http_error(f"{base_url}/api/train", {"splits_dir": "x"}, code=403)
        _expect_http_error(
            f"{base_url}/api/train",
            {"splits_dir": "x"},
            code=403,
            token="test-token",
            origin="http://evil.example",
        )
        _expect_http_error(f"{base_url}/api/train", {"splits_dir": "x"}, code=415, token="test-token", content_type="text/plain")
        _expect_http_error(
            f"{base_url}/api/train",
            {"splits_dir": "data/processed/splits", "epochs": [1]},
            code=400,
            token="test-token",
        )
        _expect_http_error(
            f"{base_url}/api/train",
            {"splits_dir": "data/processed/splits", "epochs": 1, "output_prefix": {"bad": True}},
            code=400,
            token="test-token",
        )
        _expect_http_error(
            f"{base_url}/api/train",
            {"splits_dir": "data/processed/splits", "epochs": float("inf")},
            code=400,
            token="test-token",
        )
        _expect_http_error(
            f"{base_url}/api/train",
            {"splits_dir": "data/processed/splits", "epochs": 201},
            code=400,
            token="test-token",
        )
        command = build_training_commands(
            {"splits_dir": "data/processed/splits", "output_prefix": "../escape"}, runs_dir, "job-x"
        )[0]
        assert ".." not in command["model_path"]
        assert str(runs_dir / "lab" / "job-x") in command["model_path"]
    finally:
        close()


def test_job_manager_failure_and_shutdown(tmp_path):
    runs_dir = tmp_path / "runs"
    manager = JobManager(runs_dir, autostart=False, runner=_failing_runner)
    job = manager.start_training({"splits_dir": "data/processed/splits", "output_prefix": "ok"})
    manager._run_job(job["id"])
    fetched = manager.get_job(job["id"])
    assert fetched is not None
    assert fetched["status"] == "failed"
    assert "boom" in fetched["error"]

    fake = _FakeProcess()
    manager._jobs["job-1"] = {"id": "job-1", "active_process": fake, "status": "running", "created_at": "now"}
    manager.shutdown()
    assert fake.terminated is True


def test_run_commands_uses_project_root_cwd(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    runs_dir = project_root / "experiments" / "runs"
    runs_dir.mkdir(parents=True)
    manager = JobManager(runs_dir, project_root=project_root, autostart=False)
    job = manager.start_training({"splits_dir": "data/processed/splits", "epochs": 1, "output_prefix": "ok"})
    seen = {}

    class FakePopen:
        def __init__(self, cmd, *, stdout, stderr, text, cwd):
            seen["cwd"] = cwd
            self.returncode = 0

        def wait(self):
            return self.returncode

    monkeypatch.setattr("wordoku_ai.lab.subprocess.Popen", FakePopen)

    fetched = manager.get_job(job["id"])
    assert fetched is not None
    _run_commands(fetched["commands"], job["id"], manager)

    assert seen["cwd"] == project_root


def _get_json(url: str, *, token: str | None = None):
    request = Request(url, headers={"X-Wordoku-Lab-Token": token} if token else {})
    with urlopen(request, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def _get_text(url: str, *, token: str | None = None):
    request = Request(url, headers={"X-Wordoku-Lab-Token": token} if token else {})
    with urlopen(request, timeout=5) as response:
        return response.read().decode("utf-8")


def _post_json(url: str, payload: dict, *, token: str | None = None, content_type: str = "application/json", origin: str | None = None):
    headers = {"Content-Type": content_type}
    if token:
        headers["X-Wordoku-Lab-Token"] = token
    if origin:
        headers["Origin"] = origin
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urlopen(request, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def _write_arena_raw(root):
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_path = raw_dir / "arena.jsonl"
    records = [
        _arena_record("puzzle-a", "easy", "WORDPLAYS"),
        _arena_record("puzzle-b", "hard", "ALGORITH"),
        _arena_record("puzzle-c", "easy", "TRACEABLE"),
    ]
    raw_path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return raw_path


def _arena_record(record_id: str, difficulty: str, word: str):
    solution = [(3*(i//9)+i//27+i%9)%9 for i in range(81)]
    puzzle = [None if index == 80 else value for index, value in enumerate(solution)]
    givens = [1] * 81
    givens[80] = 0
    return {
        "schemaVersion": 1,
        "id": record_id,
        "word": word.lower(),
        "displayWord": word,
        "difficulty": difficulty,
        "generation": {"source": "test"},
        "puzzle": {"cells": puzzle, "givensMask": givens, "givenCount": 80},
        "solution": {"cells": solution},
        "validation": {"isValid": True},
    }


def _expect_http_error(url: str, payload: dict, *, code: int, token: str | None = None, content_type: str = "application/json", origin: str | None = None):
    headers = {"Content-Type": content_type}
    if token:
        headers["X-Wordoku-Lab-Token"] = token
    if origin:
        headers["Origin"] = origin
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=5):
            raise AssertionError("expected HTTP error")
    except HTTPError as error:
        assert error.code == code


def _expect_get_http_error(url: str, *, code: int, token: str | None = None):
    request = Request(url, headers={"X-Wordoku-Lab-Token": token} if token else {})
    try:
        with urlopen(request, timeout=5):
            raise AssertionError("expected HTTP error")
    except HTTPError as error:
        assert error.code == code


def _failing_runner(commands, job_id, manager):
    raise RuntimeError("boom")


class _FakeProcess:
    def __init__(self):
        self.terminated = False

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.terminated = True


def test_arena_disagreements_are_available_beyond_first_page(monkeypatch):
    from urllib.parse import urlencode
    from wordoku_ai.benchmark import load_manifest, verified, read

    manifest = load_manifest()
    validation = read(verified(manifest["validation"]))
    models = discover_model_registry(Path("experiments/runs").resolve(), Path("experiments").resolve())
    for checkpoint in validation["checkpoints"].values():
        assert any(m["model_path"] == checkpoint["path"] and m["model_exists"] for m in models)
    results = validation["results"]
    expected = set(results["base-adaptive"]["misses"]) ^ set(results["augmented-adaptive"]["misses"])
    handler = make_handler(runs_dir="experiments/runs",experiments_dir="experiments",lab_token="test-token")
    url, close = start_server(handler, monkeypatch)
    try:
        query = urlencode(dict(raw_path=manifest["validation_data"]["path"], mode="disagreements", limit=len(expected)))
        actual = _get_json(url + "/api/arena/puzzles?" + query, token="test-token")["puzzles"]
        assert {row["id"] for row in actual} == expected
        target = discover_arena_puzzles(manifest["demo"]["path"], project_root=".", difficulty="target-27")
        assert target and all(p["difficulty"] == "target-27" for p in target)
    finally:
        close()


def test_live_arena_replays_both_packaged_checkpoints():
    import pytest
    pytest.importorskip("torch")
    from wordoku_ai.benchmark import load_manifest, read, verified

    m = load_manifest()
    models = read(verified(m["validation"]))["checkpoints"]
    puzzle = json.loads(verified(m["demo"]).read_text().splitlines()[1])
    result = compare_arena(dict(
        raw_path=m["demo"]["path"],puzzle_index=1,
        model_a_path=models["augmented"]["path"],model_b_path=models["base"]["path"],
        strategy="beam", beam_width=8,max_nodes=500,
    ),project_root=".")
    for run in result["runs"]:
        trace = run["trace"]
        assert trace["summary"]["prune_contradictions"]
        assert trace["events"][-1]["board_after"] == puzzle["solution"]["cells"]


def test_all_form_numeric_defaults_are_valid():
    from decimal import Decimal
    from html.parser import HTMLParser
    from wordoku_ai.lab import INDEX_HTML

    invalid = []
    class Inputs(HTMLParser):
        def handle_starttag(self, tag, attrs):
            a = dict(attrs)
            if tag != "input" or a.get("type") != "number" or not a.get("value"):
                return
            value = Decimal(a["value"])
            if "min" in a:
                assert value >= Decimal(a["min"])
            if "max" in a:
                assert value <= Decimal(a["max"])
            step = a.get("step","1")
            if step != "any" and (value - Decimal(a.get("min",a["value"]))) % Decimal(step):
                invalid.append(a["name"])
    Inputs().feed(INDEX_HTML)
    assert not invalid


def test_arena_reproduces_frozen_adaptive_disagreements():
    import pytest
    pytest.importorskip("torch")
    from wordoku_ai.benchmark import load_manifest, read, verified
    m = load_manifest()
    v = read(verified(m["validation"]))
    diff = discover_model_differences("experiments/runs", "experiments")
    ids = diff["interesting_puzzles"]["disagreements"]
    assert ids
    for puzzle in ids:
        response = compare_arena(dict(raw_path=m["validation_data"]["path"],puzzle_id=puzzle,
            model_a_path=v["checkpoints"]["base"]["path"],model_b_path=v["checkpoints"]["augmented"]["path"],
            strategy="adaptive_beam"),project_root=".")
        for run, policy in zip(response["runs"],["base","augmented"]):
            trace = run["trace"]
            assert trace["summary"]["solved"] == (puzzle not in v["results"][policy+"-adaptive"]["misses"])
            attempts = trace["summary"]["adaptive_attempts"]
            assert len(attempts) > 1
            for number, attempt in enumerate(attempts, start=1):
                frames = [e for e in trace["search_events"] if e["attempt"] == number]
                assert frames
                assert any(e["type"] == "expand" for e in frames)
                assert len(frames) <= 80
                assert frames[0]["sequence"] == 1
                assert frames[-1]["sequence"] >= attempt["nodes_expanded"]
                assert trace["summary"]["search_events_truncated"]


def test_champion_label_distinguishes_archive_from_frozen_result(tmp_path):
    import shutil
    from wordoku_ai.lab import INDEX_HTML, latest_champion

    shutil.copy("experiments/champion_20260617.json", tmp_path)
    assert "archived" in latest_champion(tmp_path)["result_label"].lower()
    assert "frozen" in latest_champion("experiments")["result_label"].lower()
    assert "fresh test set" not in INDEX_HTML


def test_adaptive_sweep_tooltips_separate_widths_and_budgets():
    import shutil
    import subprocess
    import pytest
    from wordoku_ai.lab import APP_JS
    from wordoku_ai.solve_sweep import parse_config

    if not shutil.which("node"):
        pytest.skip("Tooltip test requires Node")
    names = [
        parse_config("adaptive:2:100,4:300:0.5").name,
        parse_config("adaptive:8:500:0.25,16:1000").name,
        "adaptive-32-64-128",
    ]
    # Run the pure formatter without loading the lab's DOM or network handlers.
    formatter = APP_JS[APP_JS.index("function tagTitle("):APP_JS.index("function tagHtml(")]
    output = subprocess.check_output(
        ["node", "-e", formatter + f"console.log(JSON.stringify({json.dumps(names)}.map(tagTitle)))"],
        text=True,
    )
    assert json.loads(output) == [
        "adaptive beam 2 (100 nodes) → 4 (300 nodes, 0.5 s)",
        "adaptive beam 8 (500 nodes, 0.25 s) → 16 (1000 nodes)",
        "adaptive beam 32→64→128",
    ]


def test_arena_retry_panels_stay_open_during_playback():
    import shutil
    import subprocess
    import pytest
    from wordoku_ai.lab import APP_JS, INDEX_HTML

    if not shutil.which("node") or subprocess.run(
        ["node", "-e", "require.resolve('jsdom')"], capture_output=True
    ).returncode:
        pytest.skip("Arena DOM test requires Node and jsdom")
    script = """
    const assert = require('node:assert/strict');
    const { JSDOM } = require('jsdom');
    const { window } = new JSDOM(HTML, { runScripts: 'outside-only' });
    let tick;
    window.setInterval = fn => { tick = fn; };
    window.fetch = () => new Promise(() => {});
    window.eval(JS + `
      const puzzle = {id: 'fixture', initial_board: [-1, -1]};
      const runs = ['A', 'B'].map(label => ({
        model: {label}, trace: {puzzle, summary: {adaptive_attempts: [{}, {}]},
          events: [{board_after: [1, -1]}, {board_after: [1, 2]}]}
      }));
      state.arena.payload = {puzzle, runs};
      renderArena();
    `);
    const root = window.document.getElementById('arena-result');
    const tab = name => window.document.querySelector('[data-tab="' + name + '"]').click();
    tab('arena');
    const click = name => root.querySelector('[data-arena="' + name + '"]').click();
    const panels = () => Array.from(root.querySelectorAll('details'), d => d.open);
    const expected = [true, false, true, true, false];
    root.querySelectorAll('details').forEach((d, i) => { d.open = expected[i]; });
    click('next');
    assert.match(root.textContent, /step 1\\/2/);
    assert.deepEqual(panels(), expected);
    click('play');
    const playLabel = () => root.querySelector('[data-arena="play"]').textContent;
    assert.equal(playLabel(), 'Pause');
    tab('replay');
    tab('arena');
    assert.equal(playLabel(), 'Play');
    assert.deepEqual(panels(), expected);
    click('play');
    tick();
    assert.match(root.textContent, /step 2\\/2/);
    click('play');
    assert.deepEqual(panels(), expected);
    window.close();
    """
    subprocess.run(
        ["node"], input=f"const HTML={json.dumps(INDEX_HTML)}, JS={json.dumps(APP_JS)};\n" + script,
        text=True, check=True,
    )
