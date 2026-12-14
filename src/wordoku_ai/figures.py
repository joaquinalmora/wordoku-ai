"""Render dependency-free SVG comparisons from the sealed benchmark result."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from wordoku_ai.benchmark import MANIFEST, load_manifest, read, verified

POLICIES = {
    "uniform": ("Uniform legal", "#566572"),
    "lcv": ("Least constraining", "#187360"),
    "mlp": ("Neural policy", "#194fa7"),
    "dfs": ("Backtracking", "#885417"),
}


def chart_rows(manifest, results):
    rows = []
    for spec in manifest["configs"]:
        name = spec["name"]
        if name not in results:
            raise ValueError(f"missing result for {name}")
        row = results[name]
        if row["policy"] != spec["policy"] or any(row[k] != v for k, v in spec["settings"].items()):
            raise ValueError(f"settings mismatch for {name}")
        if (
            row["record_count"] != manifest["test"]["count"]
            or row["solve_rate"] != row["solved_count"] / row["record_count"]
        ):
            raise ValueError(f"invalid counts for {name}")
        rows.append((name, row))
    return rows


def render(rows, metric, title, device):
    rate = metric == "solve_rate"
    scale = 410 / (1 if rate else max(row[metric] for _, row in rows))
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="880",
        role="img",
        fill="#212721",
        **{"font-family": "Helvetica, Arial, sans-serif", "font-size": "16"},
    )
    ET.SubElement(svg, "title").text = title
    ET.SubElement(svg, "rect", width="880", height="100%", fill="#fffefa")

    def label(x, y, value, size=16, weight="normal", anchor="start"):
        ET.SubElement(
            svg,
            "text",
            x=str(x),
            y=str(y),
            **{"font-size": str(size), "font-weight": weight, "text-anchor": anchor},
        ).text = value

    label(24, 36, title, 25, "bold")
    count = rows[0][1]["record_count"]
    label(
        24,
        64,
        f"{count:,} unique puzzles per policy    /    "
        + (
            "Fraction solved, bars scaled from 0 to 100%"
            if rate
            else f"{device.upper()}, milliseconds per puzzle, nearest-rank p95"
        ),
    )
    y = 84
    group = None
    for name, row in rows:
        policy = row["policy"]
        if row["strategy"] == "backtrack":
            header = "Depth-first backtracking"
            policy = "dfs"
        elif row["strategy"] == "adaptive_beam":
            header = "Adaptive beam   /   " + " then ".join(str(a[0]) for a in row["adaptive_attempts"])
        else:
            header = f"Beam {row['beam_width']}   /   {row['max_nodes']:,} expansions allowed"
        if group != header:
            group = header
            y += 27
            label(24, y, group, 16, "bold")
            y += 5
        y += 26
        text, color = POLICIES[policy]
        label(35, y, text if policy != "dfs" else f"{row['max_nodes']:,} allowed")
        ET.SubElement(svg, "rect", x="213", y=str(y - 13), width="410", height="14", fill="#e5e7e5")
        value = row[metric]
        ET.SubElement(
            svg,
            "rect",
            x="213",
            y=str(y - 13),
            width=f"{scale * value:.4f}",
            height="14",
            fill=color,
            **{"data-run": name, "data-value": str(value)},
        )
        label(
            845,
            y,
            f"{row['solved_count']:,} solved   {value:.2%}" if rate else f"{1000 * value:.2f} ms",
            16,
            "normal",
            "end",
        )
    svg.set("height", str(y + 30))
    svg.set("viewBox", f"0 0 880 {y + 30}")
    return ET.tostring(svg, encoding="unicode"), scale


def generate_figures(manifest_path=MANIFEST, output_dir="experiments/figures"):
    manifest = load_manifest(manifest_path)
    receipt = read(Path(manifest_path).with_name("receipt.json"))
    report = read(verified(receipt["test"]))
    if report["manifest"] != receipt["manifest"]:
        raise ValueError("result does not belong to this manifest")
    rows = chart_rows(manifest, report["results"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    index = dict(inputs=receipt, written=[])
    for metric, title in (
        ("solve_rate", "Puzzles solved by search budget"),
        ("p95_solve_seconds", "95th percentile search time"),
    ):
        svg, scale = render(rows, metric, title, manifest["environment"]["device"])
        name = metric + ".svg"
        (output / name).write_text(svg + "\n")
        index["written"].append(dict(name=name, metric=metric, scale=scale, caption=title))
    (output / "figures_manifest.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--output-dir", default="experiments/figures")
    args = parser.parse_args(argv)
    print(json.dumps(generate_figures(args.manifest, args.output_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
