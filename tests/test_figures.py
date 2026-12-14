from xml.etree import ElementTree
import pytest

from wordoku_ai.benchmark import read, MANIFEST
from wordoku_ai.figures import generate_figures, chart_rows


def test_bar_lengths_and_labels_come_from_pinned_results(tmp_path):
    report = read(MANIFEST.with_name("test.json"))["results"]
    index = generate_figures(MANIFEST, tmp_path)
    for figure in index["written"]:
        svg = ElementTree.parse(tmp_path / figure["name"])
        marks = svg.findall(".//*[@data-run]")
        assert len(marks) == len(report)
        assert max(float(m.attrib["y"]) for m in marks) + 14 < float(svg.getroot().attrib["height"])
        for mark in marks:
            row = report[mark.attrib["data-run"]]
            value = row[figure["metric"]]
            assert float(mark.attrib["width"]) == pytest.approx(figure["scale"] * value, abs=0.001)
            assert float(mark.attrib["data-value"]) == value
            if figure["metric"] == "solve_rate":
                assert f"{row['solved_count']:,}" in "".join(svg.getroot().itertext())


def test_missing_width_never_substituted():
    results = read(MANIFEST.with_name("test.json"))["results"]
    results["mlp-beam4"] = results.pop("mlp-beam8")
    with pytest.raises(ValueError, match="mlp-beam8"):
        chart_rows(read(MANIFEST), results)


def test_missing_manifest_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_figures(tmp_path / "missing.json", tmp_path)


def test_timing_caption_uses_recorded_device(tmp_path, monkeypatch):
    from wordoku_ai import figures

    manifest = read(MANIFEST)
    manifest["environment"].update(device="cuda:1", platform="Linux")
    monkeypatch.setattr(figures, "load_manifest", lambda path: manifest)
    generate_figures(MANIFEST, tmp_path)
    caption = (tmp_path / "p95_solve_seconds.svg").read_text()
    assert "cuda:1" in caption.lower()
    assert "Mac CPU" not in caption
