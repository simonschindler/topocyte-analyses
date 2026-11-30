"""Tests of the report builder parts (report/parts.py) and the build_report.py skeleton. Run from the study folder:
.venv/bin/python -m pytest report/test_report_parts.py -q"""
import base64
import functools
import json
import re
import subprocess
from io import BytesIO
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import field_layers
from report import build_report, parts


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


def test_stamp_marks_dirty_tree(tmp_path):
    study = tmp_path / "gtex-liver-topo-gnn"
    (study / "report").mkdir(parents=True)
    (tmp_path / "gtex-liver-viewer").mkdir()
    (study / ".gitignore").write_text("out/\n")
    (study / "a.py").write_text("x = 1\n")
    (tmp_path / "gtex-liver-viewer" / "serve.py").write_text("y = 1\n")
    (tmp_path / "other.txt").write_text("outside the stamped folders\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()

    s = parts.stamp(tmp_path)
    assert s["commit"] == head
    assert s["dirty"] is False
    assert re.match(r"\d{4}-\d{2}-\d{2}", s["built"])

    (study / "out").mkdir()
    (study / "out" / "results.json").write_text("{}")  # ignored output
    (tmp_path / "other.txt").write_text("changed, but outside the stamped folders\n")
    (study / "report_phase1.html").write_text("<html></html>")  # the report output itself is not code
    (study / "report_phase1.html.tmp").write_text("<html>")  # nor its temporary file during a build
    assert parts.stamp(tmp_path)["dirty"] is False

    (study / "new.py").write_text("z = 1\n")  # untracked, not ignored
    assert parts.stamp(tmp_path)["dirty"] is True
    (study / "new.py").unlink()
    (tmp_path / "gtex-liver-viewer" / "serve.py").write_text("y = 2\n")  # tracked, modified
    assert parts.stamp(tmp_path)["dirty"] is True

    html = parts.stamp_html(parts.stamp(tmp_path))
    assert "uncommitted working tree" in html


def test_missing_value_renders_not_recorded():
    html = parts.reproduce_block({
        "commit": "abc123",
        "settings": {"TOGL_VARIANT": "comp", "TOGL_SYM": None},
        "commands": ["sbatch togl.sbatch"],
        "seeds": None,
        "hardware": None,
        "job_ids": [],
    })
    assert "abc123" in html and "TOGL_VARIANT" in html and "sbatch togl.sbatch" in html
    # TOGL_SYM, seeds, hardware, job_ids and every field not given at all
    n_fields_absent = len([k for k, _ in parts.REPRO_FIELDS
                           if k not in ("commit", "settings", "commands", "seeds", "hardware", "job_ids")])
    assert html.count("not recorded") == 4 + n_fields_absent
    for _, label in parts.REPRO_FIELDS:
        assert parts.esc(label) in html

    df = pd.DataFrame({"model": ["gin", "togl"], "spearman": [0.5, np.nan]})
    t = parts.table(df, "Spearman", {"spearman": "{:.3f}"})
    assert "0.500" in t and "not recorded" in t and "<caption>Spearman</caption>" in t

    for v in (pd.NA, np.float32("nan"), np.nan, float("inf"), pd.NaT):
        assert "not recorded" in parts.reproduce_block({"seeds": v}).split("Seeds")[1].split("</dd>")[0]
    t = parts.table(pd.DataFrame({"x": pd.array([1, pd.NA], dtype="Int64")}), "c")
    assert t.count("not recorded") == 1


def test_forest_svg_has_zero_line_and_one_row_per_comparison():
    rows = [
        {"label": "togl − control", "delta": 0.001, "lo": -0.022, "hi": 0.024},
        {"label": "togl − gin", "delta": -0.011, "lo": -0.042, "hi": 0.017},
        {"label": "gfl − gfl_values", "delta": 0.03, "lo": 0.005, "hi": 0.06},
    ]
    svg = parts.forest_svg(rows, "Δ Spearman, 95% CI")
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert svg.count('class="zero"') == 1
    assert svg.count('class="row"') == 3
    assert "togl − control" in svg and "Δ Spearman, 95% CI" in svg
    # the zero line sits between the extremes of the intervals
    x0 = float(re.search(r'class="zero" x1="([\d.]+)"', svg).group(1))
    xs = [float(x) for x in re.findall(r'class="ci" x1="([\d.]+)"', svg)]
    assert min(xs) < x0


def _layer(tmp_path, values, name="fm_filt_0", diverging=False, ref_arrays=None):
    """A u16rg layer in <tmp>/viewer/GTEX-TEST-0001/ and, if ref_arrays, its fold-0 cohort sidecar; a fold-1
    sidecar of the same layer name is always written, to show that map_pair cannot pick it up."""
    png, lo, hi = field_layers.encode(values)
    viewer = tmp_path / "viewer"
    slide_dir = viewer / "GTEX-TEST-0001"
    slide_dir.mkdir(parents=True)
    path = slide_dir / f"{name}.png"
    path.write_bytes(png)
    entry = field_layers.layer_entry(name, "Virchow2 TOGL filtration 1", "viridis", lo, hi, f"{name}__f0", diverging)
    if ref_arrays is not None:
        field_layers.write_ref(viewer, f"{name}__f0", "cohort: 101 slides of fold model 0", 101, ref_arrays)
    field_layers.write_ref(viewer, f"{name}__f1", "cohort: 99 slides of fold model 1", 99, [np.ones((2, 2)) * 50])
    return path, entry


def _img_rgba(img_html):
    data = re.search(r'src="data:image/png;base64,([^"]+)"', img_html).group(1)
    return np.asarray(Image.open(BytesIO(base64.b64decode(data))).convert("RGBA"))


def test_map_pair_has_two_images_and_viewer_link(tmp_path):
    rng = np.random.default_rng(0)
    values = rng.normal(size=(40, 60))
    values[:10, :10] = np.nan
    path, entry = _layer(tmp_path, values, ref_arrays=[values, values * 2])
    html = parts.map_pair(path, entry, 30, stage=2, fold=0)
    assert html.count("<img") == 2
    assert "GTEX-TEST-0001" in html and "stage 2" in html and "fold 0" in html
    assert "cohort: 101 slides of fold model 0" in html and "fold model 1" not in html
    links = re.findall(r'href="([^"]+)"', html)
    q = [parse_qs(urlparse(link.replace("&amp;", "&")).query) for link in links]
    assert {"slide": ["GTEX-TEST-0001"], "layer": ["fm_filt_0"], "scale": ["cohort"], "from": ["2"],
            "to": ["98"]} in q
    assert any(x["scale"] == ["slide"] for x in q)
    # downsampled to 30 px wide, NaN transparent, valid pixels opaque
    rgba = _img_rgba(html)
    assert rgba.shape[1] == 30
    assert rgba[0, 0, 3] == 0 and rgba[-1, -1, 3] == 255


def test_map_pair_without_cohort_reference_shows_slide_scaling_only(tmp_path):
    path, entry = _layer(tmp_path, np.arange(12.0).reshape(3, 4))  # only the fold-1 sidecar exists
    html = parts.map_pair(path, entry, 20, stage="<b>", fold="1&2")
    assert html.count("<img") == 1
    assert "no cohort reference" in html and "fold model 1" not in html
    assert "<b>" not in html and "stage &lt;b&gt;" in html and "fold 1&amp;2 model" in html



def test_map_pair_links_name_the_run_whose_viewer_they_need(tmp_path):
    path, entry = _layer(tmp_path, np.arange(12.0).reshape(3, 4), ref_arrays=[np.arange(12.0)])
    html = parts.map_pair(path, entry, 20, fold=0, viewer_run="togl_fm",
                          viewer_start="bash start_togl_fm_viewer.sh togl_fm")
    assert html.count(">view in viewer (togl_fm)</a>") == 2
    assert "run togl_fm, started with <code>bash start_togl_fm_viewer.sh togl_fm</code> (port 8766)" in html
    plain = parts.map_pair(path, entry, 20, fold=0)
    assert ">view in viewer</a>" in plain and "Viewer links" not in plain

def test_viewer_link_format():
    assert parts.viewer_link("GTEX-1", "si_share", "slide") == \
        "http://127.0.0.1:8766/?slide=GTEX-1&layer=si_share&scale=slide&from=2&to=98"
    assert parts.viewer_link("GTEX-1", "x", "cohort", base="http://127.0.0.1:8767/").startswith(
        "http://127.0.0.1:8767/?slide=GTEX-1&layer=x&scale=cohort")
    with pytest.raises(ValueError):
        parts.viewer_link("GTEX-1", "x", "fold")


def test_check_size_raises_above_limit(tmp_path, capsys):
    page = tmp_path / "r.html"
    page.write_text('<main><section id="a">' + "x" * 300_000 + '</section><section id="b">y</section></main>')
    parts.check_size(page, budget_mb=1, fail_mb=2)
    out = capsys.readouterr().out
    assert "a" in out and "b" in out and "MB" in out
    with pytest.raises(RuntimeError):
        parts.check_size(page, budget_mb=0.1, fail_mb=0.2)


# --- build_report.py: phase 2 refuses incomplete inputs ---

def _complete_phase2_fixture(root):
    m = build_report.manifest("phase2")
    for res in m["results"]:
        p = root / res["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "complete_runs": {k: m["repeats"] for k in res["models"]},
            "metrics": {k: {"spearman": {"mean": 0.5}} for k in res["models"]},
            "paired": {},
        }))
    for folder in m["exports"]:
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / "x").write_text("")
    for f in m["result_files"]:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("")
    return m


def test_phase2_inputs_complete_fixture_passes(tmp_path):
    _complete_phase2_fixture(tmp_path)
    assert build_report.check_inputs(build_report.manifest("phase2"), tmp_path) == []


def test_phase2_refuses_missing_model_entry(tmp_path):
    m = _complete_phase2_fixture(tmp_path)
    res = m["results"][-1]
    p = tmp_path / res["path"]
    d = json.loads(p.read_text())
    gone = res["models"][-1]
    d["complete_runs"][gone] = m["repeats"] - 1  # an incomplete model
    p.write_text(json.dumps(d))
    problems = build_report.check_inputs(m, tmp_path)
    assert len(problems) == 1 and gone in problems[0]
    with pytest.raises(build_report.BuildRefused):
        build_report.build("phase2", root=tmp_path, repo=tmp_path, out=tmp_path / "r.html")
    assert not (tmp_path / "r.html").exists()

    del d["metrics"][gone]
    d["complete_runs"][gone] = m["repeats"]
    p.write_text(json.dumps(d))
    assert len(build_report.check_inputs(m, tmp_path)) == 1


def test_phase2_refuses_missing_export_folder(tmp_path):
    m = _complete_phase2_fixture(tmp_path)
    folder = tmp_path / m["exports"][0]
    for f in folder.iterdir():
        f.unlink()
    folder.rmdir()
    problems = build_report.check_inputs(m, tmp_path)
    assert len(problems) == 1 and m["exports"][0] in problems[0]
    with pytest.raises(build_report.BuildRefused):
        build_report.build("phase2", root=tmp_path, repo=tmp_path, out=tmp_path / "r.html")


def test_phase1_skeleton_builds(tmp_path):
    out = tmp_path / "r.html"
    build_report.build("phase1", out=out)
    html = out.read_text()
    assert "<style>" in html and "--ground" in html
    assert 'class="stamp' in html
    for sec in build_report.manifest("phase1")["sections"]:
        assert f'id="{sec["id"]}"' in html


def test_over_limit_build_keeps_the_last_good_report(tmp_path, monkeypatch):
    out = tmp_path / "r.html"
    out.write_text("last good report")
    strict = functools.partial(parts.check_size, budget_mb=0, fail_mb=1e-6)
    monkeypatch.setattr(build_report.parts, "check_size", strict)
    with pytest.raises(RuntimeError):
        build_report.build("phase1", out=out)
    assert out.read_text() == "last good report"
    assert not (tmp_path / "r.html.tmp").exists()
