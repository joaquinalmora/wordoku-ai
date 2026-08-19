"""Publication-style figure generator for the Wordoku AI solver study.

Reads the structured run logs already written under ``experiments/runs`` (plus
the recorded champion and the production training run) and renders a small set
of narrative figures into ``experiments/figures``. The figures back the written
results report and intentionally do not retrain or re-evaluate anything; they
only visualize artifacts that already exist.

The ablation *dimension* for a sweep (contradiction pruning, cell-selection
heuristic, score mode, temperature) is encoded in the run filename rather than
inside the JSON, so the comparison set is curated explicitly below instead of
auto-discovered. Missing source files are skipped and recorded in the manifest
so the command still succeeds on a partial workspace.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Brand palette shared with the simulator/report surfaces.
PAPER = "#faf7f1"
PANEL = "#fffdf8"
INK = "#20201d"
MUTED = "#6d685f"
LINE = "#d8d0c2"
ACCENT = "#1a47a6"
ACCENT_SOFT = "#aac3ec"
OK = "#177245"
WARN = "#a45b12"
BAD = "#a43333"

PRODUCTION_PREFIX = "wordoku-production-15000-20260614_h256"


def _rc() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": PANEL,
            "axes.edgecolor": LINE,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": LINE,
            "grid.alpha": 0.6,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.family": "sans-serif",
            "font.size": 11,
            "figure.dpi": 130,
            "savefig.facecolor": PAPER,
            "savefig.bbox": "tight",
        }
    )


def _load(runs_dir: Path, filename: str) -> dict[str, Any] | None:
    path = runs_dir / filename
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _results_by_name(payload: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not payload:
        return {}
    return {r["name"]: r for r in payload.get("results", []) if "name" in r}


def _beam_x(name: str) -> float:
    if name == "greedy":
        return 1.0
    digits = "".join(ch for ch in name if ch.isdigit())
    return float(digits) if digits else 0.0


class FigureBuilder:
    """Render the study figures, tracking which ones were produced."""

    def __init__(self, runs_dir: Path, experiments_dir: Path, output_dir: Path):
        self.runs_dir = runs_dir
        self.experiments_dir = experiments_dir
        self.output_dir = output_dir
        self.written: list[dict[str, str]] = []
        self.skipped: list[dict[str, str]] = []

    # -- infrastructure -------------------------------------------------
    def _save(self, fig: "plt.Figure", name: str, caption: str) -> None:
        path = self.output_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        self.written.append({"name": name, "path": str(path), "caption": caption})

    def _skip(self, name: str, reason: str) -> None:
        self.skipped.append({"name": name, "reason": reason})

    def build_all(self) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fig_accuracy_vs_solve()
        self.fig_beam_width_curve()
        self.fig_accuracy_compute_pareto()
        self.fig_cell_selector_ablation()
        self.fig_design_choices()
        self.fig_training_curve()
        self.fig_seven_failures()
        self.fig_architecture_bakeoff()
        self.fig_rl_finetuning()
        manifest = {
            "figures_dir": str(self.output_dir),
            "written": self.written,
            "skipped": self.skipped,
        }
        (self.output_dir / "figures_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return manifest

    # -- figures --------------------------------------------------------
    def fig_accuracy_vs_solve(self) -> None:
        """Headline: per-cell accuracy vs full-puzzle solve rate."""
        training = _load(
            self.runs_dir,
            "torch_mlp_h256_e20_failure_augmented_production_20260614.json",
        )
        champion = self._champion()
        if not training or not champion:
            self._skip("accuracy_vs_solve", "missing training run or champion")
            return
        random_acc = float(
            training.get("candidate_random_expected_accuracy", {}).get("test", 0.0)
        )
        cell_acc = float(training.get("accuracy", {}).get("test", 0.0))
        solve_rate = float(champion.get("result", {}).get("solve_rate", 0.0))

        fig, ax = plt.subplots(figsize=(6.6, 4.4))
        labels = [
            "Random guess\n(per-cell acc.)",
            "Model\n(per-cell acc.)",
            "Solver\n(full-puzzle\nsolve rate)",
        ]
        values = [random_acc, cell_acc, solve_rate]
        colors = [MUTED, ACCENT_SOFT, ACCENT]
        bars = ax.bar(labels, values, color=colors, edgecolor=INK, linewidth=0.8, width=0.6)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value * 100:.1f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        # The first two bars are a per-cell metric; the third is a different metric
        # (full-puzzle solve rate). Separate them so the axis is not read as one scale.
        ax.axvline(1.5, color=LINE, linewidth=1.0, zorder=0)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Score (higher is better)")
        ax.set_title("Search closes the gap that a weak per-cell model leaves open")
        ax.margins(x=0.05)
        ax.set_axisbelow(True)
        self._save(
            fig,
            "accuracy_vs_solve",
            "Per-cell model accuracy versus full-puzzle solve rate on the held-out test set.",
        )

    def fig_beam_width_curve(self) -> None:
        """Solve rate as a function of beam width, with and without pruning."""
        base = _results_by_name(_load(self.runs_dir, f"{PRODUCTION_PREFIX}_val_sweep_temp10.json"))
        prune = _results_by_name(
            _load(self.runs_dir, f"{PRODUCTION_PREFIX}_val_search_prune_sweep_temp10.json")
        )
        if not base and not prune:
            self._skip("beam_width_curve", "missing baseline and prune sweeps")
            return
        fig, ax = plt.subplots(figsize=(6.6, 4.4))
        for results, label, color, marker in (
            (base, "beam search", ACCENT_SOFT, "o"),
            (prune, "beam + constraint pruning", ACCENT, "s"),
        ):
            if not results:
                continue
            # Greedy (beam=1) is a different regime and far below the beam range; it
            # is shown in the accuracy/compute frontier figure instead of clipping
            # this one's y-axis. Keep only true beam-search widths here.
            items = sorted(
                (r for r in results.values() if r["name"] != "greedy"),
                key=lambda r: _beam_x(r["name"]),
            )
            xs = [_beam_x(r["name"]) for r in items]
            ys = [float(r["solve_rate"]) for r in items]
            ax.plot(xs, ys, marker=marker, color=color, linewidth=2, label=label, markersize=7)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Beam width (log scale)")
        ax.set_ylabel("Validation solve rate")
        ax.set_title("Constraint pruning dominates raw beam width")
        ax.legend(frameon=False)
        ax.set_ylim(0.93, 1.005)
        self._save(
            fig,
            "beam_width_curve",
            "Validation solve rate versus beam width, with and without contradiction pruning.",
        )

    def fig_accuracy_compute_pareto(self) -> None:
        """Solve rate versus average model calls (accuracy/compute trade-off)."""
        series = [
            ("beam search", f"{PRODUCTION_PREFIX}_val_sweep_temp10.json", ACCENT_SOFT, "o"),
            (
                "beam + pruning",
                f"{PRODUCTION_PREFIX}_val_search_prune_sweep_temp10.json",
                ACCENT,
                "s",
            ),
            ("wide beam", f"{PRODUCTION_PREFIX}_val_wide_beam_sweep_temp10.json", WARN, "^"),
        ]
        loaded = [
            (label, _results_by_name(_load(self.runs_dir, fn)), color, marker)
            for label, fn, color, marker in series
        ]
        if not any(results for _, results, _, _ in loaded):
            self._skip("accuracy_compute_pareto", "no pareto source sweeps found")
            return
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        for label, results, color, marker in loaded:
            if not results:
                continue
            items = sorted(results.values(), key=lambda r: float(r.get("average_model_calls", 0)))
            xs = [float(r.get("average_model_calls", 0)) for r in items]
            ys = [float(r["solve_rate"]) for r in items]
            ax.plot(xs, ys, marker=marker, color=color, linewidth=1.6, label=label, markersize=7, alpha=0.9)
        ax.set_xlabel("Average model calls per puzzle (lower = cheaper)")
        ax.set_ylabel("Validation solve rate")
        ax.set_title("Accuracy / compute frontier")
        ax.legend(frameon=False, loc="lower right")
        self._save(
            fig,
            "accuracy_compute_pareto",
            "Validation solve rate versus average model calls across search strategies.",
        )

    def fig_cell_selector_ablation(self) -> None:
        """The decisive ablation: cell-selection heuristic."""
        variants = [
            ("MRV\n(most constrained)", f"{PRODUCTION_PREFIX}_val_sweep_temp10.json"),
            ("first empty", f"{PRODUCTION_PREFIX}_val_selector_first_sweep_temp10.json"),
            (
                "max candidates",
                f"{PRODUCTION_PREFIX}_val_selector_max_candidates_sweep_temp10.json",
            ),
        ]
        rows = []
        for label, fn in variants:
            results = _results_by_name(_load(self.runs_dir, fn))
            if "beam32" in results:
                rows.append((label, float(results["beam32"]["solve_rate"])))
        if not rows:
            self._skip("cell_selector_ablation", "no selector sweeps found")
            return
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        labels = [r[0] for r in rows]
        values = [r[1] for r in rows]
        best = max(values)
        # Winner-vs-rest only; no colour key needed.
        colors = [OK if v == best else MUTED for v in values]
        bars = ax.bar(labels, values, color=colors, edgecolor=INK, linewidth=0.8, width=0.6)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value * 100:.1f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Validation solve rate (beam 32)")
        ax.set_title("The search heuristic, not the network, makes it solvable")
        ax.set_axisbelow(True)
        self._save(
            fig,
            "cell_selector_ablation",
            "Solve rate by cell-selection heuristic at beam width 32.",
        )

    def fig_design_choices(self) -> None:
        """Beam-32 solve rate across the main design decisions."""
        base = _results_by_name(_load(self.runs_dir, f"{PRODUCTION_PREFIX}_val_sweep_temp10.json"))
        prune = _results_by_name(
            _load(self.runs_dir, f"{PRODUCTION_PREFIX}_val_search_prune_sweep_temp10.json")
        )
        rank = _results_by_name(_load(self.runs_dir, f"{PRODUCTION_PREFIX}_val_score_rank_sweep_temp10.json"))
        temp15 = _results_by_name(_load(self.runs_dir, f"{PRODUCTION_PREFIX}_val_sweep.json"))
        rows: list[tuple[str, float]] = []
        if "beam32" in prune:
            rows.append(("+ contradiction\npruning", float(prune["beam32"]["solve_rate"])))
        if "beam32" in base:
            rows.append(("baseline\n(log-prob, T=1.0)", float(base["beam32"]["solve_rate"])))
        if "beam32" in temp15:
            rows.append(("temperature 1.5", float(temp15["beam32"]["solve_rate"])))
        if "beam32" in rank:
            rows.append(("score = rank", float(rank["beam32"]["solve_rate"])))
        if not rows:
            self._skip("design_choices", "no design-choice sweeps found")
            return
        rows.sort(key=lambda r: r[1], reverse=True)
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        labels = [r[0] for r in rows]
        values = [r[1] for r in rows]
        best = max(values)
        # Winner-vs-rest, not one colour per bar: colour carries one bit of meaning.
        colors = [OK if v == best else ACCENT for v in values]
        bars = ax.barh(labels, values, color=colors, edgecolor=INK, linewidth=0.8, height=0.62)
        for bar, value in zip(bars, values):
            ax.text(value + 0.008, bar.get_y() + bar.get_height() / 2, f"{value * 100:.2f}%",
                    ha="left", va="center", color=INK, fontweight="bold", fontsize=9)
        ax.set_xlim(0, 1.08)
        ax.invert_yaxis()
        ax.set_xlabel("Validation solve rate (beam 32) — full 0–100% scale")
        ax.set_title("Effect of each solver design choice")
        ax.set_axisbelow(True)
        self._save(
            fig,
            "design_choices",
            "Beam-32 validation solve rate across solver design choices.",
        )

    def fig_training_curve(self) -> None:
        training = _load(
            self.runs_dir,
            "torch_mlp_h256_e20_failure_augmented_production_20260614.json",
        )
        if not training:
            self._skip("training_curve", "missing production training run")
            return
        loss = training.get("loss", {}).get("train_by_epoch", [])
        val_acc = training.get("accuracy_by_epoch", {}).get("val", [])
        if not loss or not val_acc:
            self._skip("training_curve", "training run lacks per-epoch history")
            return
        random_acc = float(training.get("candidate_random_expected_accuracy", {}).get("val", 0.0))
        best_epoch = int(training.get("best_epoch", 0))
        epochs = list(range(1, len(loss) + 1))

        # Two stacked panels with a shared x-axis: loss and accuracy are different
        # units, so they do not share a y-axis. All reference markers go into the
        # legends rather than as floating text over the data.
        fig, (ax_loss, ax_acc) = plt.subplots(
            2, 1, sharex=True, figsize=(6.8, 5.8), gridspec_kw={"height_ratios": [1, 1]}
        )

        ax_loss.plot(epochs, loss, color=WARN, marker="o", markersize=4, linewidth=1.8, label="train loss")
        ax_loss.set_ylabel("Train loss")
        ax_loss.legend(frameon=False, loc="upper right")
        ax_loss.set_axisbelow(True)

        acc_epochs = epochs[: len(val_acc)]
        ax_acc.plot(acc_epochs, val_acc, color=ACCENT, marker="s", markersize=4, linewidth=1.8, label="validation accuracy")
        if random_acc:
            ax_acc.axhline(
                random_acc, color=MUTED, linestyle="--", linewidth=1.2,
                label=f"random legal guess ({random_acc * 100:.1f}%)",
            )
        if best_epoch:
            ax_acc.axvline(
                best_epoch, color=OK, linestyle=":", linewidth=1.6,
                label=f"best checkpoint (epoch {best_epoch})",
            )
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Validation accuracy")
        ax_acc.legend(frameon=False, loc="lower right")
        ax_acc.set_axisbelow(True)

        fig.suptitle("Training dynamics (h256 failure-augmented MLP)", fontweight="bold")
        fig.tight_layout()
        self._save(
            fig,
            "training_curve",
            "Top: training loss falls each epoch. Bottom: validation per-cell accuracy "
            "plateaus near 59–60% (well above the random legal-guess baseline); the dotted "
            "line marks the early-stopped best checkpoint.",
        )

    def fig_seven_failures(self) -> None:
        diagnostic = _load(
            self.runs_dir,
            f"{PRODUCTION_PREFIX}_test_prune_failures_wide_diagnostic.json",
        )
        results = _results_by_name(diagnostic)
        if not results:
            self._skip("seven_failures", "missing wide-beam failure diagnostic")
            return
        items = sorted(results.values(), key=lambda r: _beam_x(r["name"]))
        labels = [r["name"] for r in items]
        solved = [int(r["solved_count"]) for r in items]
        total = int(items[0].get("record_count", max(solved) if solved else 0))
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        colors = [OK if s == total else ACCENT_SOFT for s in solved]
        bars = ax.bar(labels, solved, color=colors, edgecolor=INK, linewidth=0.8, width=0.6)
        for bar, s in zip(bars, solved):
            ax.text(bar.get_x() + bar.get_width() / 2, s + 0.08, f"{s}/{total}", ha="center", va="bottom", fontweight="bold")
        ax.set_ylim(0, total + 1)
        ax.set_ylabel("Puzzles recovered")
        ax.set_title(f"The {total} residual failures are search budget, not model error")
        ax.set_axisbelow(True)
        self._save(
            fig,
            "seven_failures",
            "Recovery of the residual hard test failures as beam width widens.",
        )

    def fig_architecture_bakeoff(self) -> None:
        """Four-way comparison on the generated split: per-cell accuracy vs solve rate."""
        archs = [
            ("MLP", "torch_mlp_generated_20260613"),
            ("Board CNN", "torch_board_cnn_generated_20260613"),
            ("Constraint GNN", "torch_constraint_graph_generated_20260613"),
            ("Transformer", "torch_transformer_generated_20260613"),
        ]
        labels: list[str] = []
        cell_acc: list[float] = []
        solve_rate: list[float] = []
        for label, stem in archs:
            training = _load(self.runs_dir, f"{stem}.json")
            sweep = _results_by_name(_load(self.runs_dir, f"{stem}_solve_sweep.json"))
            if not training or not sweep:
                continue
            best = sweep.get("beam8") or sweep.get("beam4")
            if best is None:
                continue
            labels.append(label)
            cell_acc.append(float(training.get("accuracy", {}).get("test", 0.0)))
            solve_rate.append(float(best["solve_rate"]))
        if len(labels) < 2:
            self._skip("architecture_bakeoff", "fewer than two architectures with runs + sweeps")
            return

        import numpy as np

        x = np.arange(len(labels))
        width = 0.38
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        b1 = ax.bar(x - width / 2, cell_acc, width, label="per-cell accuracy (test)", color=ACCENT_SOFT, edgecolor=INK, linewidth=0.8)
        b2 = ax.bar(x + width / 2, solve_rate, width, label="full-puzzle solve rate (beam 8)", color=ACCENT, edgecolor=INK, linewidth=0.8)
        for bars in (b1, b2):
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{bar.get_height() * 100:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Score")
        ax.set_title("Architecture bake-off (generated split, identical search)")
        ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1))
        ax.set_axisbelow(True)
        self._save(
            fig,
            "architecture_bakeoff",
            "Per-cell accuracy and beam-8 solve rate for four architectures on the generated split.",
        )

    def fig_rl_finetuning(self) -> None:
        """REINFORCE fine-tuning: reward curve + before/after greedy solve rate."""
        run = _load(self.runs_dir, "torch_mlp_rl_generated_20260613.json")
        rewards = (run or {}).get("reward_by_update", [])
        if not run or not rewards:
            self._skip("rl_finetuning", "missing RL run log")
            return
        before = float(run.get("val_greedy_solve_before", 0.0))
        after = float(run.get("val_greedy_solve_after", 0.0))
        updates = list(range(1, len(rewards) + 1))
        window = max(1, min(20, len(rewards) // 5))
        smoothed = [
            sum(rewards[max(0, i - window + 1) : i + 1]) / len(rewards[max(0, i - window + 1) : i + 1])
            for i in range(len(rewards))
        ]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.2), gridspec_kw={"width_ratios": [2.1, 1]})
        ax1.plot(updates, rewards, color=ACCENT_SOFT, linewidth=0.8, alpha=0.35, label="batch mean reward (noisy)")
        ax1.plot(updates, smoothed, color=ACCENT, linewidth=2.4, label=f"rolling mean ({window})")
        ax1.set_xlabel("REINFORCE update")
        ax1.set_ylabel("Episode solve reward")
        ax1.set_title("Policy-gradient reward")
        ax1.legend(frameon=False, loc="lower right", fontsize=9)
        ax1.set_axisbelow(True)

        bars = ax2.bar(["before", "after"], [before, after], color=[MUTED, ACCENT], edgecolor=INK, linewidth=0.8, width=0.6)
        for bar, value in zip(bars, [before, after]):
            ax2.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value * 100:.1f}%", ha="center", va="bottom", fontweight="bold")
        ax2.set_ylim(0, 1.0)
        ax2.set_ylabel("Val greedy solve rate")
        ax2.set_title("Greedy solve")
        ax2.set_axisbelow(True)
        fig.suptitle("RL fine-tuning on the solve reward", fontweight="bold", y=1.04)
        fig.tight_layout()
        self._save(
            fig,
            "rl_finetuning",
            "REINFORCE fine-tuning reward curve and before/after greedy solve rate.",
        )

    def _champion(self) -> dict[str, Any] | None:
        candidates = sorted(self.experiments_dir.glob("champion*.json"))
        latest: dict[str, Any] | None = None
        for path in candidates:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if payload.get("champion_type") == "wordoku_solver_champion":
                latest = payload
        return latest


def generate_figures(
    runs_dir: str | Path = "experiments/runs",
    experiments_dir: str | Path = "experiments",
    output_dir: str | Path = "experiments/figures",
) -> dict[str, Any]:
    """Render all study figures and return the manifest."""
    _rc()
    builder = FigureBuilder(Path(runs_dir), Path(experiments_dir), Path(output_dir))
    return builder.build_all()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render narrative figures for the Wordoku AI solver study."
    )
    parser.add_argument("runs_dir", nargs="?", default="experiments/runs", help="Directory with run JSON logs")
    parser.add_argument("--experiments-dir", default="experiments", help="Directory holding champion*.json")
    parser.add_argument("--output-dir", default="experiments/figures", help="Directory to write PNG figures")
    args = parser.parse_args(argv)

    try:
        manifest = generate_figures(args.runs_dir, args.experiments_dir, args.output_dir)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
