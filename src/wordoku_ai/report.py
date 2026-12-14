"""Static experiment dashboard generator for Wordoku AI runs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import sys
from typing import Any

from wordoku_ai.benchmark import MANIFEST
from wordoku_ai.champion import frozen_result


def load_report_data(runs_dir: str | Path) -> dict[str, Any]:
    """Load known run JSON files from ``runs_dir`` for dashboard rendering."""
    runs_dir = Path(runs_dir)
    training_runs: list[dict[str, Any]] = []
    solve_sweeps: list[dict[str, Any]] = []
    champions: list[dict[str, Any]] = []
    skipped_files: list[str] = []

    if not runs_dir.exists():
        raise ValueError(f"runs directory does not exist: {runs_dir}")

    for path in sorted(runs_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            skipped_files.append(str(path))
            continue

        if not isinstance(payload, dict):
            skipped_files.append(str(path))
            continue
        if payload.get("model_type") in {"torch_mlp", "torch_board_cnn", "torch_constraint_graph", "torch_transformer"}:
            training_runs.append(_with_source(payload, path))
        elif payload.get("sweep_type") == "solve_strategy_sweep":
            solve_sweeps.append(_with_source(payload, path))

    for path in sorted(runs_dir.parent.glob("champion*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            skipped_files.append(str(path))
            continue
        if payload.get("champion_type") == "wordoku_solver_champion":
            champions.append(_with_source(payload, path))

    manifest = runs_dir.parent / MANIFEST.relative_to("experiments")
    training_runs.sort(key=lambda run: run.get("source_path", ""))
    solve_sweeps.sort(key=lambda sweep: sweep.get("source_path", ""))
    champions.sort(key=lambda champion: champion.get("source_path", ""))
    return {
        "runs_dir": str(runs_dir),
        "training_runs": training_runs,
        "solve_sweeps": solve_sweeps,
        "champions": champions,
        "selected": frozen_result(manifest) if manifest.exists() else None,
        "skipped_files": skipped_files,
    }


def write_html_report(
    runs_dir: str | Path,
    output_path: str | Path,
    *,
    refresh_seconds: int | None = None,
) -> dict[str, Any]:
    """Write a static HTML dashboard from structured experiment run logs."""
    if refresh_seconds is not None and refresh_seconds < 1:
        raise ValueError("refresh_seconds must be at least 1")

    output_path = Path(output_path)
    report_data = load_report_data(runs_dir)
    html = render_html_report(report_data, refresh_seconds=refresh_seconds)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return {
        "output_path": str(output_path),
        "runs_dir": report_data["runs_dir"],
        "training_run_count": len(report_data["training_runs"]),
        "solve_sweep_count": len(report_data["solve_sweeps"]),
        "champion_count": len(report_data["champions"]),
        "skipped_file_count": len(report_data["skipped_files"]),
        "refresh_seconds": refresh_seconds,
    }


def render_html_report(
    report_data: dict[str, Any],
    *,
    refresh_seconds: int | None = None,
) -> str:
    """Return dashboard HTML for loaded report data."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    training_runs = report_data["training_runs"]
    solve_sweeps = report_data["solve_sweeps"]
    champions = report_data["champions"]
    best_val = _best_metric(training_runs, ("best_val_accuracy",))
    best_beam8 = _best_sweep_rate(solve_sweeps, "beam8")
    latest_run = training_runs[-1] if training_runs else None

    parts = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta name="description" content="Wordoku AI experiment dashboard">',
    ]
    if refresh_seconds is not None:
        parts.append(f'<meta http-equiv="refresh" content="{refresh_seconds}">')
    parts.extend(
        [
            "<title>Wordoku AI Experiments</title>",
            "<style>",
            _css(),
            "</style>",
            "</head>",
            "<body>",
            '<a class="skip-link" href="#main">Skip to content</a>',
            '<header class="page-header">',
            "<div>",
            "<p class=\"eyebrow\">Wordoku AI</p>",
            "<h1>Experiment Dashboard</h1>",
            f"<p>Generated {escape(generated_at)} from <code>{escape(report_data['runs_dir'])}</code>.</p>",
            "</div>",
            '<div class="status-strip" aria-label="Top metrics">',
            _metric("Training runs", str(len(training_runs))),
            _metric("Solve sweeps", str(len(solve_sweeps))),
            _metric("Archive · best validation", _format_percent(best_val)),
            _metric("Archive · best beam 8", _format_percent(best_beam8)),
            "</div>",
            "</header>",
            '<main id="main">',
        ]
    )
    if report_data.get("selected"):
        parts.append(_render_champion(report_data["selected"]))
    parts.append("<h2>Historical experiments</h2>")
    parts.append("<p>Earlier logs counted expansions as model calls. Their timings and counts come from different datasets and search settings.</p>")
    if latest_run is not None:
        parts.append(_render_live_status(latest_run))
    parts.extend(_render_champion(champion) for champion in champions)
    parts.append(_render_training_runs(training_runs))
    parts.append(_render_solve_sweeps(solve_sweeps))
    parts.append(_render_speed_benchmarks(solve_sweeps))
    parts.extend(
        [
            "</main>",
            "</body>",
            "</html>",
        ]
    )
    return "\n".join(parts) + "\n"


def _with_source(payload: dict[str, Any], path: Path) -> dict[str, Any]:
    copied = dict(payload)
    copied["source_path"] = str(path)
    return copied


def _render_live_status(run: dict[str, Any]) -> str:
    completed = int(run.get("completed_epochs", len(run.get("epoch_history", []))))
    total = int(run.get("epochs", completed or 1))
    progress = completed / total if total else 0.0
    status = str(run.get("status", "complete"))
    return "\n".join(
        [
            '<section class="live-panel" aria-labelledby="live-title">',
            '<div class="section-heading">',
            '<div><p class="eyebrow">Latest run</p><h2 id="live-title">Training Progress</h2></div>',
            f'<span class="status-badge {escape(status)}">{escape(status)}</span>',
            "</div>",
            f"<p><code>{escape(str(run.get('model_path', 'unknown model')))}</code></p>",
            '<div class="progress-row">',
            f'<div class="progress-track" aria-label="Epoch progress"><span style="width: {_clamp_percent(progress)}%"></span></div>',
            f"<strong>{completed}/{total} epochs</strong>",
            "</div>",
            _render_epoch_table(run.get("epoch_history", []), compact=True),
            "</section>",
        ]
    )


def _render_champion(champion: dict[str, Any] | None) -> str:
    if champion is None:
        return _empty_section("Champion", "No champion report has been generated yet.")
    result = champion.get("result", {})
    solver = champion.get("solver", {})
    model = champion.get("model", {})
    heading = "Frozen neural policy" if "summary" in champion else "Archived Champion"
    if "summary" in champion:
        strategy = champion["summary"]
    elif solver.get("strategy") == "adaptive_beam":
        widths = (str(attempt["beam_width"]) for attempt in solver["adaptive_attempts"])
        strategy = "Adaptive beam " + " / ".join(widths)
    else:
        strategy = "Beam " + str(solver.get("beam_width", "unknown"))

    return "\n".join(
        [
            '<section class="live-panel champion-panel" aria-label="Solver result">',
            '<div class="section-heading">',
            f"<h2>{heading}</h2>",
            f"<span>{escape(strategy)}</span>",
            "</div>",
            f'<p><code>{escape(str(model.get("path", "unknown model")))}</code></p>',
            '<div class="mini-metrics">',
            _metric("Solved", f"{result.get('solved_count', 0)}/{result.get('record_count', 0)}"),
            _metric("Solve rate", _format_percent(result.get("solve_rate"))),
            _metric("Expansions", _format_number(result.get("total_nodes_expanded"))),
            _metric("Avg time", f"{_format_decimal(result.get('average_solve_seconds'))}s"),
            "</div>",
            f'<p class="source">Temperature {escape(str(solver.get("temperature", "n/a")))} · <code>{escape(str(champion.get("source_path", "")))}</code></p>',
            "</section>",
        ]
    )


def _render_training_runs(runs: list[dict[str, Any]]) -> str:
    if not runs:
        return _empty_section("Training Progress", "No torch training run logs were found.")
    rows = []
    for run in runs:
        rows.append(
            "\n".join(
                [
                    '<article class="run-panel">',
                    '<div class="run-topline">',
                    f"<h3>{escape(_model_label(run))}</h3>",
                    f"<span>{escape(str(run.get('status', 'complete')))}</span>",
                    "</div>",
                    '<div class="mini-metrics">',
                    _metric("Epochs", f"{run.get('completed_epochs', len(run.get('epoch_history', [])))}/{run.get('epochs', '')}"),
                    _metric("Best val", _format_percent(run.get("best_val_accuracy"))),
                    _metric("Test acc", _format_percent(_nested_get(run, ("accuracy", "test")))),
                    _metric("Examples/s", _format_number(run.get("examples_per_second"))),
                    "</div>",
                    _render_epoch_bars(run.get("epoch_history", [])),
                    f'<p class="source"><code>{escape(str(run.get("source_path", "")))}</code></p>',
                    "</article>",
                ]
            )
        )
    return "\n".join(
        [
            '<section aria-labelledby="training-title">',
            '<div class="section-heading"><div><p class="eyebrow">Models</p><h2 id="training-title">Training Progress</h2></div></div>',
            '<div class="run-grid">',
            *rows,
            "</div>",
            "</section>",
        ]
    )


def _render_solve_sweeps(sweeps: list[dict[str, Any]]) -> str:
    if not sweeps:
        return _empty_section("Solve Sweeps", "No solve strategy sweep logs were found.")
    rows = []
    for sweep in sweeps:
        rows.append(
            "\n".join(
                [
                    '<article class="sweep-panel">',
                    f"<h3>{escape(_model_label(sweep))}</h3>",
                    f"<p>{int(sweep.get('record_count', 0))} held-out puzzles</p>",
                    _render_sweep_table(sweep.get("results", [])),
                    f'<p class="source"><code>{escape(str(sweep.get("source_path", "")))}</code></p>',
                    "</article>",
                ]
            )
        )
    return "\n".join(
        [
            '<section aria-labelledby="sweeps-title">',
            '<div class="section-heading"><div><p class="eyebrow">Solving</p><h2 id="sweeps-title">Solve Sweeps</h2></div></div>',
            '<div class="sweep-grid">',
            *rows,
            "</div>",
            "</section>",
        ]
    )


def _render_speed_benchmarks(sweeps: list[dict[str, Any]]) -> str:
    rows = []
    for sweep in sweeps:
        model = _model_label(sweep)
        temperature = sweep.get("temperature", 1.0)
        for result in sweep.get("results", []):
            rows.append((model, temperature, result))
    if not rows:
        return _empty_section("Speed Benchmarks", "No solve sweep timing data was found.")

    table_rows = []
    for model, temperature, result in rows:
        table_rows.append(
            "<tr>"
            f"<td>{escape(model)}</td>"
            f"<td>{escape(str(result.get('name', '')))}</td>"
            f"<td>{_format_decimal(temperature)}</td>"
            f"<td>{_format_percent(result.get('solve_rate'))}</td>"
            f"<td>{_format_percent(result.get('hard_solve_rate'))}</td>"
            f"<td>{_format_decimal(result.get('average_model_calls'))}</td>"
            f"<td>{_format_decimal(result.get('average_solve_seconds'))}s</td>"
            "</tr>"
        )
    return "\n".join(
        [
            '<section aria-labelledby="speed-title">',
            '<div class="section-heading"><div><p class="eyebrow">Runtime</p><h2 id="speed-title">Speed Benchmarks</h2></div></div>',
            '<table class="metric-table">',
            "<thead><tr><th>Model</th><th>Strategy</th><th>Temp</th><th>Solve</th><th>Hard</th><th>Calls</th><th>Time</th></tr></thead>",
            "<tbody>",
            *table_rows,
            "</tbody>",
            "</table>",
            "</section>",
        ]
    )


def _render_epoch_table(history: list[dict[str, Any]], *, compact: bool = False) -> str:
    if not history:
        return '<p class="muted">No epoch metrics written yet.</p>'
    rows = []
    visible = history[-5:] if compact else history
    for epoch in visible:
        rows.append(
            "<tr>"
            f"<td>{int(epoch.get('epoch', 0))}</td>"
            f"<td>{_format_decimal(epoch.get('train_loss'))}</td>"
            f"<td>{_format_percent(epoch.get('val_accuracy'))}</td>"
            f"<td>{_format_decimal(epoch.get('train_seconds'))}s</td>"
            "</tr>"
        )
    return "\n".join(
        [
            '<table class="metric-table">',
            "<thead><tr><th>Epoch</th><th>Loss</th><th>Val acc</th><th>Time</th></tr></thead>",
            "<tbody>",
            *rows,
            "</tbody>",
            "</table>",
        ]
    )


def _render_epoch_bars(history: list[dict[str, Any]]) -> str:
    if not history:
        return '<p class="muted">No epoch metrics written yet.</p>'
    rows = []
    for epoch in history[-10:]:
        val_accuracy = float(epoch.get("val_accuracy", 0.0) or 0.0)
        rows.append(
            '<div class="bar-row">'
            f'<span>e{int(epoch.get("epoch", 0))}</span>'
            f'<div class="bar-track"><span style="width: {_clamp_percent(val_accuracy)}%"></span></div>'
            f"<strong>{_format_percent(val_accuracy)}</strong>"
            "</div>"
        )
    return '<div class="bar-list" aria-label="Validation accuracy by epoch">' + "\n".join(rows) + "</div>"


def _render_sweep_table(results: list[dict[str, Any]]) -> str:
    if not results:
        return '<p class="muted">No strategy results in this sweep.</p>'
    rows = []
    for row in results:
        rows.append(
            "<tr>"
            f"<td>{escape(str(row.get('name', '')))}</td>"
            f"<td>{int(row.get('solved_count', 0))}/{int(row.get('record_count', 0))}</td>"
            f"<td>{_format_percent(row.get('solve_rate'))}</td>"
            f"<td>{_format_percent(row.get('hard_solve_rate'))}</td>"
            f"<td>{_format_decimal(row.get('average_model_calls'))}</td>"
            f"<td>{_format_decimal(row.get('average_solve_seconds'))}s</td>"
            "</tr>"
        )
    return "\n".join(
        [
            '<table class="metric-table">',
            "<thead><tr><th>Strategy</th><th>Solved</th><th>Rate</th><th>Hard</th><th>Calls</th><th>Time</th></tr></thead>",
            "<tbody>",
            *rows,
            "</tbody>",
            "</table>",
        ]
    )


def _empty_section(title: str, message: str) -> str:
    return (
        f'<section aria-labelledby="{escape(title.lower().replace(" ", "-"))}">'
        f"<h2>{escape(title)}</h2><p class=\"muted\">{escape(message)}</p></section>"
    )


def _metric(label: str, value: str) -> str:
    return f'<div class="metric"><span>{escape(label)}</span><strong>{escape(value)}</strong></div>'


def _model_label(run: dict[str, Any]) -> str:
    model_path = str(run.get("model_path", "unknown model"))
    return Path(model_path).stem or model_path


def _best_metric(runs: list[dict[str, Any]], path: tuple[str, ...]) -> float | None:
    values = [_nested_get(run, path) for run in runs]
    numeric = [float(value) for value in values if isinstance(value, int | float)]
    return max(numeric) if numeric else None


def _best_sweep_rate(sweeps: list[dict[str, Any]], strategy_name: str) -> float | None:
    values = []
    for sweep in sweeps:
        for result in sweep.get("results", []):
            if result.get("name", "").partition("-cap")[0] == strategy_name and isinstance(result.get("solve_rate"), int | float):
                values.append(float(result["solve_rate"]))
    return max(values) if values else None


def _nested_get(payload: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _format_percent(value: Any) -> str:
    if not isinstance(value, int | float):
        return "n/a"
    return f"{float(value) * 100:.1f}%"


def _format_decimal(value: Any) -> str:
    if not isinstance(value, int | float):
        return "n/a"
    return f"{float(value):.4f}"


def _format_number(value: Any) -> str:
    if not isinstance(value, int | float):
        return "n/a"
    return f"{float(value):,.0f}"


def _clamp_percent(value: float) -> str:
    return f"{min(max(value, 0.0), 1.0) * 100:.1f}"


def _css() -> str:
    return """
:root {
  color-scheme: light;
  --paper: #f7f4ee;
  --ink: #1f2523;
  --muted: #65706c;
  --line: #d9d3c8;
  --panel: #fffdf8;
  --accent: #16736a;
  --accent-soft: #dcebe6;
  --warning: #b76318;
}
* { box-sizing: border-box; }
html { background: var(--paper); color: var(--ink); font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
body { margin: 0; }
.skip-link { position: absolute; left: 16px; top: -48px; background: var(--ink); color: var(--paper); padding: 8px 12px; border-radius: 6px; }
.skip-link:focus { top: 16px; }
.page-header { display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(320px, 0.8fr); gap: 24px; align-items: end; padding: 32px; border-bottom: 1px solid var(--line); }
h1, h2, h3, p { margin-top: 0; }
h1 { margin-bottom: 10px; font-size: 40px; line-height: 1.05; font-weight: 760; }
h2 { margin-bottom: 0; font-size: 24px; line-height: 1.2; }
h3 { margin-bottom: 6px; font-size: 17px; line-height: 1.25; overflow-wrap: anywhere; }
p { color: var(--muted); line-height: 1.55; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.92em; }
main { padding: 24px 32px 40px; }
section { margin-bottom: 28px; }
.eyebrow { margin-bottom: 6px; color: var(--accent); font-size: 12px; font-weight: 760; text-transform: uppercase; }
.status-strip, .mini-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.metric { min-width: 0; padding: 12px; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
.metric span { display: block; color: var(--muted); font-size: 12px; }
.metric strong { display: block; margin-top: 4px; font-size: 20px; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.section-heading, .run-topline { display: flex; justify-content: space-between; gap: 16px; align-items: center; margin-bottom: 12px; }
.live-panel, .run-panel, .sweep-panel { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 18px; }
.run-grid, .sweep-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
.status-badge { padding: 4px 8px; border-radius: 999px; background: var(--accent-soft); color: var(--accent); font-size: 12px; font-weight: 760; text-transform: uppercase; }
.status-badge.running { background: #fff0d9; color: var(--warning); }
.progress-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 12px; align-items: center; margin: 12px 0 16px; }
.progress-track, .bar-track { height: 10px; overflow: hidden; background: #e9e2d7; border-radius: 999px; }
.progress-track span, .bar-track span { display: block; height: 100%; background: var(--accent); }
.metric-table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.metric-table th, .metric-table td { padding: 9px 8px; border-bottom: 1px solid var(--line); text-align: right; font-size: 13px; }
.metric-table th:first-child, .metric-table td:first-child { text-align: left; }
.bar-list { display: grid; gap: 8px; margin-top: 14px; }
.bar-row { display: grid; grid-template-columns: 34px minmax(0, 1fr) 58px; gap: 8px; align-items: center; font-size: 13px; font-variant-numeric: tabular-nums; }
.source { margin: 12px 0 0; font-size: 12px; overflow-wrap: anywhere; }
.muted { color: var(--muted); }
@media (max-width: 760px) {
  .page-header { grid-template-columns: 1fr; padding: 24px 18px; }
  main { padding: 18px; }
  h1 { font-size: 32px; }
  .status-strip, .mini-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .run-grid, .sweep-grid { grid-template-columns: 1fr; }
}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a static HTML dashboard from Wordoku AI run logs."
    )
    parser.add_argument(
        "runs_dir",
        nargs="?",
        default="experiments/runs",
        help="Directory containing structured run JSON files",
    )
    parser.add_argument(
        "--output-path",
        default="experiments/reports/index.html",
        help="Path to write the HTML report",
    )
    parser.add_argument(
        "--refresh-seconds",
        type=int,
        default=None,
        help="Optional browser auto-refresh interval for live training views",
    )
    args = parser.parse_args(argv)

    try:
        summary = write_html_report(
            args.runs_dir,
            args.output_path,
            refresh_seconds=args.refresh_seconds,
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
