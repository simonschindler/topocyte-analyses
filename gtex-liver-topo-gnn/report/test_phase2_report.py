"""Tests of the built Phase 2 report (report_phase2.html). Run from the study folder:
.venv/bin/python -m pytest report/ -q

The built-report tests are skipped when report_phase2.html does not exist (build it with
sbatch report/build_report.sbatch phase2). PHASE2_REPORT=<path> checks another build, PHASE2_ROOT=<folder> reads its
sources from another study folder (a test fixture). The source lookup is the independent one of
test_phase1_report.py, extended here (also independently of report/sources.py) by the CSV and archive forms that
only the Phase 2 report uses.
"""
import ast
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from report import test_phase1_report as t1

STUDY = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("PHASE2_ROOT", STUDY))
REPORT = Path(os.environ.get("PHASE2_REPORT", STUDY / "report_phase2.html"))
needs_report = pytest.mark.skipif(not REPORT.exists(), reason="report_phase2.html not built")

SUPERSEDED = ["exp-4-1", "exp-4-2", "exp-4-3", "exp-4-4"]
CURRENT = ["exp-4-5", "exp-4-6", "exp-4-7"]
SUP_TAG = "Superseded by 4.5"


def _independent(src: str):
    rel, _, key = src.partition("#")
    p = ROOT / rel
    if not p.exists():
        return None
    if p.suffix == ".npz":
        z = np.load(p)
        name, _, rest = key.partition(".")
        if name not in z.files:
            return None
        a = z[name]
        return float(np.sum(a)) if rest == "sum" else (a.ravel()[int(rest)].item() if rest else a.item())
    if p.suffix == ".py":  # also dict constants with later item assignments: REGS.v2.0
        name, *path = key.split(".")
        v = None
        for node in ast.parse(p.read_text()).body:  # the assignment, then item assignments (REGS["v2"] = ...)
            if not isinstance(node, ast.Assign):
                continue
            tgt = node.targets[0]
            if v is None and getattr(tgt, "id", None) == name:
                v = eval(ast.unparse(node.value), {"__builtins__": {}})
            elif v is not None and isinstance(tgt, ast.Subscript) and getattr(tgt.value, "id", None) == name:
                v[eval(ast.unparse(tgt.slice))] = eval(ast.unparse(node.value), {"__builtins__": {}})
        for k in path:
            v = v[int(k)] if isinstance(v, (tuple, list)) else v[k]
        return v
    if p.suffix == ".csv":
        m = re.match(r"(median|mean|value|sum|min|max)\(([^;]*);(.*)\)$", key.strip())
        if m:
            op, col, conds = m.groups()
            df = pd.read_csv(p, dtype=str)
            for cond in [c.strip() for c in conds.split(",") if c.strip()]:
                c, val = [x.strip() for x in cond.split("=", 1)]
                df = df[df[c] == val]
            s = df[col.strip()]
            if op == "value":
                if len(s) != 1 or pd.isna(s.iloc[0]):
                    return None
                try:
                    return float(s.iloc[0])
                except ValueError:
                    return s.iloc[0]
            x = pd.to_numeric(s)
            return {"median": x.median, "mean": x.mean, "sum": x.sum, "min": x.min, "max": x.max}[op]()
        m = re.match(r"(median|mean)\((.*)\)$", key.strip())
        if m:
            x = pd.to_numeric(pd.read_csv(p, dtype=str)[m.group(2).strip()])
            return getattr(x, m.group(1))()
    old = t1.STUDY
    t1.STUDY = ROOT
    try:
        return t1._independent(src)
    finally:
        t1.STUDY = old


def _parse():
    p = t1._Tagged()
    p.feed(REPORT.read_text(encoding="utf-8"))
    return p


def _sections(html: str) -> dict:
    """{section id: its html} (sections are not nested)."""
    out = {}
    for m in re.finditer(r'<section id="([^"]+)">(.*?)</section>', html, re.S):
        out[m.group(1)] = m.group(2)
    return out


@needs_report
def test_phase2_report_numbers_match_results_json():
    items = _parse().items
    assert len(items) >= 400, f"only {len(items)} tagged numbers; the report body is not generated from the files"
    srcs = {s.partition("#")[0] for s, _, _ in items}
    for f in ("out/togl/results.json", "out/togl_fm/results.json", "out/togl_sym/results.json",
              "out/togl_fm_sym/results.json", "out/togl_domain_metrics.csv", "out/togl_domain_metrics_sym.csv",
              "out/togl_stripe_check.csv", "out/togl_stripe_check_sym.csv", "report/run_metadata.json",
              "out/togl_fm/pca.npz"):
        assert f in srcs, f"nothing tagged from {f}"
    tagged = {s for s, _, _ in items}
    for f in ("out/togl_sym/results.json", "out/togl_fm_sym/results.json"):  # the H1 models are in the report
        for m in ("gfl_h01", "gfl_h1"):
            assert f"{f}#metrics.{m}.spearman.mean" in tagged, (f, m)
    zeros = {s for s, dv, _ in items if ".csv#count(" in s and dv == "0"}
    assert not zeros, f"CSV counts of 0 (filter spelled wrong?): {sorted(zeros)}"
    bad = []
    for src, dv, text in items:
        truth = _independent(src)
        if isinstance(truth, (np.floating, np.integer)):
            truth = truth.item()
        if dv is None:  # rendered as "not recorded": the source must really lack it
            if truth is not None or "not recorded" not in text or src.partition("#")[0].endswith(".py"):
                bad.append((src, "untagged value", text, truth))
            continue
        shown = ast.literal_eval(dv) if not dv.startswith("np.") else None
        if isinstance(truth, str):
            ok = shown == truth and truth in text
        elif isinstance(truth, bool):
            ok = shown is truth and t1._displayed_matches(text, truth)
        else:
            ok = (truth is not None and shown is not None and abs(float(shown) - float(truth))
                  <= 1e-12 * max(1.0, abs(float(truth))) and t1._displayed_matches(text, truth))
        if not ok:
            bad.append((src, dv, text, truth))
    assert not bad, f"{len(bad)} tagged values differ from their source, e.g. {bad[:5]}"


def _check_superseded(sections: dict):
    for sid in SUPERSEDED:
        body = sections[sid]
        assert f'<p class="note superseded">{SUP_TAG}' in body[:600], f"{sid}: no superseded note at the top"
        for cap in re.findall(r"<caption>(.*?)</caption>", body, re.S):
            assert SUP_TAG in cap, (sid, "table", cap[:80])
        caps = re.findall(r"<figcaption>(.*?)</figcaption>", body, re.S)
        assert caps, f"{sid}: no figures"
        for cap in caps:
            assert SUP_TAG in cap, (sid, "figure", cap[:80])
    for sid in CURRENT:
        assert SUP_TAG not in sections[sid], f"{sid} is current but carries the superseded label"
    # the cross-experiment maps: every figure of a 4.1-4.4 layer is labelled, the others are not
    for cap in re.findall(r"<figcaption>(.*?)</figcaption>", sections.get("maps", ""), re.S):
        one_way = "(4.1)" in cap or "(4.2)" in cap or "(4.3)" in cap or "(4.4)" in cap
        assert (SUP_TAG in cap) == one_way, cap[:120]


@needs_report
def test_superseded_sections_are_labelled():
    html = REPORT.read_text(encoding="utf-8")
    p = _parse()
    assert p.max_depth == 1, "nested <section> elements"
    assert p.section_ids == ["verdict", "status", "data", "methods", *SUPERSEDED, *CURRENT, "maps", "known-issues",
                             "reproduce"]
    assert "Content added in Task" not in html
    sections = _sections(html)
    _check_superseded(sections)
    # the 4.5 section explains the one-way edges where it finds them
    assert "to_undirected" in sections["exp-4-5"] and "TOGL_SYM" in sections["exp-4-5"]
    for sid in [*SUPERSEDED, *CURRENT]:
        assert "exploratory (Phase 1 was NO-GO)" in sections[sid], sid
    # the panel: per-experiment sections show the order-0 slides, section 5 all 12 with H&E
    panel = pd.read_csv(ROOT / "report" / "panel_phase2.csv")
    for s in panel.loc[panel["order"] == 0, "slide"]:
        for sid in [*SUPERSEDED, *CURRENT]:
            assert f"?slide={s}&amp;" in sections[sid], (sid, s)
    for s in panel["slide"]:
        assert f'alt="H&amp;E {s}"' in sections["maps"], s
        assert f"?slide={s}&amp;layer=si_share&amp;scale=cohort" in sections["maps"], s


def test_superseded_labels_on_rendered_sections():
    """Without a build: render the superseded and current experiment sections from the study's files and check the
    labels (the maps of 4.1-4.5 exist already)."""
    from report import build_report, phase2_sections

    m = build_report.manifest("phase2")
    ctx = {"root": STUDY, "manifest": m, "stamp": {"commit": "x" * 40, "dirty": False, "built": "now"},
           "base": m["viewer"]["base"], "panel": pd.read_csv(STUDY / "report" / "panel_phase2.csv"),
           "meta": json.loads((STUDY / "report" / "run_metadata.json").read_text())}
    secs = {s["id"]: s for s in m["sections"]}
    out = {}
    for sid in ["exp-4-1", "exp-4-3", "exp-4-5"]:
        out[sid] = build_report._section_html(secs[sid], ctx)
        assert secs[sid]["render"] is phase2_sections.SECTIONS[sid]
    for sid, html in out.items():
        body = _sections(html)[sid]
        if sid == "exp-4-5":
            assert SUP_TAG not in body
            continue
        assert f'<p class="note superseded">{SUP_TAG}' in body[:600]
        caps = re.findall(r"<(?:fig)?caption>(.*?)</(?:fig)?caption>", body, re.S)
        assert caps and all(SUP_TAG in c for c in caps)


@needs_report
def test_readings_name_their_graph():
    """Every generated comparison line of a Reading list starts with its graph (review I1)."""
    sections = _sections(REPORT.read_text(encoding="utf-8"))
    for sid in [*SUPERSEDED, *CURRENT]:
        body = sections[sid]
        reading = body[body.index("<h3>Reading</h3>"):body.index("<h3>Known flaws</h3>")]
        lines = re.findall(r"<li>(.*?)</li>", reading, re.S)
        cmp_lines = [ln for ln in lines if "95% CI" in ln and "the CI" in ln and "one-way run" not in ln]
        assert cmp_lines, sid
        for ln in cmp_lines:
            assert re.match(r'<span class="graph">(composition|Virchow2) graph:</span>', ln), (sid, ln[:100])


@needs_report
def test_verdict_table_is_complete():
    """Section 0 lists each topological model against its control, GIN and ridge; reference rows; uncomputed pairs
    say so; the GIN context sentence is there (review I2)."""
    body = _sections(REPORT.read_text(encoding="utf-8"))["verdict"]
    for f in ("out/togl_sym/results.json", "out/togl_fm_sym/results.json"):
        for k in ("togl_regstrong_minus_gin", "togl_regv2_minus_gin", "control_minus_gin", "gfl_values_minus_gin",
                  "gfl_h01_minus_gin", "gfl_h1_minus_gfl_values"):
            assert f'data-src="{f}#paired.{k}.delta_spearman"' in body, (f, k)
    rows = re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td>", body, re.S)
    labels = [r[0] for r in rows]
    assert sum("GFL H1 − GIN" in lab for lab in labels) == 2
    for lab, cell in rows:
        if "GFL H1 − GIN" in lab or "reg. v2 − ridge" in lab:
            assert "not computed" in cell, lab
    assert "<strong>Against GIN.</strong>" in body and "<em>reference:" in body


class _StubN:
    """A Numbers stand-in: value(src) from a dict, N(src, fmt) formats it."""

    def __init__(self, d):
        self.d = d

    def value(self, src):
        return self.d.get(src)

    def __call__(self, src, fmt):
        return fmt.format(self.d[src])


def test_gin_context_calls_only_a_models_own_control_matched():
    from report import phase2_sections as p2
    b = p2.RSC
    d = {b + f"paired.{k}.delta_spearman": v for k, v in [
        ("togl_minus_gin", 0.029), ("control_minus_gin", 0.040), ("togl_regstrong_minus_gin", 0.034),
        ("togl_regstrong_minus_control_regstrong", 0.001)]}
    d[b + "paired.togl_regstrong_minus_control_regstrong.ci.0"] = -0.01
    d[b + "paired.togl_regstrong_minus_control_regstrong.ci.1"] = 0.01
    text = p2._gin_context(_StubN(d), [(b, "togl_minus_gin"), (b, "togl_regstrong_minus_gin")])
    togl, reg = text.split("; composition graph, ")[0], text.split("; composition graph, ")[1]
    assert "matched control: capacity control" in togl
    assert "matched control" not in reg
    assert "unregularised capacity control: capacity control" in reg
    assert "its own control, capacity control + regulariser v1, strong, was not compared with GIN" in reg
    assert "for TOGL + regulariser v1, strong the unregularised capacity control" in text
    # once the own control is compared with GIN, it is used and called matched
    d[b + "paired.control_regstrong_minus_gin.delta_spearman"] = 0.030
    text = p2._gin_context(_StubN(d), [(b, "togl_regstrong_minus_gin")])
    assert "matched control: capacity control + regulariser v1, strong − GIN +0.030 (less)" in text
    assert "unregularised" not in text
