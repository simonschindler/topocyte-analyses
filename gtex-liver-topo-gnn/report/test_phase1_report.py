"""Tests of the built Phase 1 report (report_phase1.html) and of report/sources.py. Run from the study folder:
.venv/bin/python -m pytest report/ -q

The built-report tests are skipped when report_phase1.html does not exist (build it with
sbatch report/build_report.sbatch phase1). The source lookup below is written independently of report/sources.py,
so a bug there cannot agree with itself.
"""
import ast
import os
import json
import re
from decimal import Decimal, InvalidOperation
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import pytest

from report import sources

STUDY = Path(__file__).resolve().parents[1]
REPORT = Path(os.environ.get("PHASE1_REPORT", STUDY / "report_phase1.html"))  # override: test another build
needs_report = pytest.mark.skipif(not REPORT.exists(), reason="report_phase1.html not built")


# --- an independent reading of a source string -------------------------------------------------------------------

def _independent(src: str):
    rel, _, key = src.partition("#")
    p = STUDY / rel
    if not p.exists():
        return None
    if p.suffix == ".json":
        v = json.loads(p.read_text())
        rest = key
        while rest:
            if isinstance(v, list):
                head, _, rest = rest.partition(".")
                v = v[int(head)]
                continue
            # the longest key of this dict that the remaining path starts with
            match = max((k for k in v if rest == k or rest.startswith(k + ".")), key=len, default=None)
            if match is None:
                return None
            v, rest = v[match], rest[len(match) + 1:]
        return v
    if p.suffix == ".py":
        name, _, idx = key.partition(".")
        for node in ast.parse(p.read_text()).body:
            if isinstance(node, ast.Assign) and node.targets[0].id == name:
                v = eval(ast.unparse(node.value), {"__builtins__": {}})
                return v[int(idx)] if idx else v
        return None
    df = pd.read_csv(p, dtype=str)
    op, arg = re.match(r"(\w+)\((.*)\)$", key.strip()).groups()
    if op == "count":
        keep = df
        for cond in [c.strip() for c in arg.split(",") if c.strip()]:
            if "==" in cond:
                a, b = [x.strip() for x in cond.split("==")]
                keep = keep[keep[a] == keep[b]]
            else:
                c, val = [x.strip() for x in cond.split("=", 1)]
                keep = keep[keep[c].notna()] if val == "*" else keep[keep[c] == val]
        return len(keep)
    x = pd.to_numeric(df[arg.strip()])
    return {"sum": x.sum(), "min": x.min(), "max": x.max()}[op]


class _Tagged(HTMLParser):
    """Every element with data-src: (src, data-value or None, its text); plus nesting of <section>."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.items, self.stack, self.depth, self.max_depth, self.section_ids = [], [], 0, 0, []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "section":
            self.depth += 1
            self.max_depth = max(self.max_depth, self.depth)
            self.section_ids.append(a.get("id"))
        if "data-src" in a:
            self.stack.append([a["data-src"], a.get("data-value"), "", tag])
        elif self.stack:
            self.stack.append(None)

    def handle_endtag(self, tag):
        if tag == "section":
            self.depth -= 1
        if self.stack:
            top = self.stack.pop()
            if top is not None:
                self.items.append(tuple(top[:3]))
                if self.stack and self.stack[-1] is not None:
                    self.stack[-1][2] += top[2]

    def handle_data(self, data):
        for frame in reversed(self.stack):
            if frame is not None:
                frame[2] += data
                break


def _parse():
    p = _Tagged()
    p.feed(REPORT.read_text(encoding="utf-8"))
    return p


def _displayed_matches(text: str, value) -> bool:
    t = text.strip().replace(",", "").replace("−", "-")
    if isinstance(value, bool):
        return t.lower() in (("pass", "go", "yes") if value else ("fail", "no-go", "no"))
    m = re.search(r"-?\d[\d.]*(?:e[-+]?\d+)?%?", t)  # the number in the text ("n = 38", "74%", "9e-05")
    if not m:
        return False
    t = m.group(0)
    pct = t.endswith("%")
    t = t.rstrip("%")
    try:
        d = Decimal(t)
    except InvalidOperation:
        return False
    v = float(value) * (100 if pct else 1)
    tol = 0.5 * 10 ** d.as_tuple().exponent
    return abs(float(d) - v) <= tol * (1 + 1e-9) + 1e-12


# --- tests ------------------------------------------------------------------------------------------------------

@needs_report
def test_phase1_report_numbers_match_results_json():
    items = _parse().items
    assert len(items) >= 150, f"only {len(items)} tagged numbers; the report body is not generated from the files"
    srcs = {s.partition("#")[0] for s, _, _ in items}
    assert {"out/phase1/results.json", "out/phase1b/results.json"} <= srcs
    # a filtered CSV count of 0 almost always means a filter value is spelled differently from the file ("4" vs
    # "4.0"); only these counts are expected to be 0
    expected_zero = {"phase1_ordinal.csv#count(stage=3.0,include=True)", "out/phase1/display_check.csv#count(error=*)"}
    zeros = {s for s, dv, _ in items if ".csv#count(" in s and dv == "0" and s not in expected_zero}
    assert not zeros, f"CSV counts of 0 (filter spelled wrong?): {sorted(zeros)}"
    bad = []
    for src, dv, text in items:
        truth = _independent(src)
        if dv is None:  # rendered as "not recorded": the source must really lack it (configs always have it)
            if truth is not None or "not recorded" not in text or src.partition("#")[0].endswith(".py"):
                bad.append((src, "untagged value", text, truth))
            continue
        shown = ast.literal_eval(dv) if not dv.startswith("np.") else None
        if isinstance(truth, str):
            ok = shown == truth
        elif isinstance(truth, bool):
            ok = shown is truth and _displayed_matches(text, truth)
        else:
            ok = (truth is not None and shown is not None and abs(float(shown) - float(truth))
                  <= 1e-12 * max(1.0, abs(float(truth))) and _displayed_matches(text, truth))
        if not ok:
            bad.append((src, dv, text, truth))
    assert not bad, f"{len(bad)} tagged values differ from their source, e.g. {bad[:5]}"


@needs_report
def test_phase1_report_structure():
    p = _parse()
    html = REPORT.read_text(encoding="utf-8")
    assert p.max_depth == 1, "nested <section> elements"
    assert p.section_ids == ["verdict", "question", "cohort", "methods", "results", "contact-sheet", "phase1b",
                             "known-issues", "reproduce"]
    assert "Content added in Task" not in html
    # the pre-fixed criteria, verbatim from the prompt (4.7): every line, without markdown markers
    prompt = (STUDY / "togl_liver_benchmark_agent_prompt.md").read_text()
    sec = prompt[prompt.index("### 4.7"):prompt.index("## 5.")].splitlines()[1:]
    text = " ".join(unescape(re.sub(r"<[^>]+>", "", html)).split())
    for line in filter(None, (ln.strip() for ln in sec)):
        line = " ".join(line.removeprefix("- ").replace("**", "").split())
        assert line in text, line
    # every panel slide in the contact sheet, with both layers and both scalings linked to port 8767
    panel = pd.read_csv(STUDY / "report" / "panel_phase1.csv")
    sheet = html[html.index('<section id="contact-sheet"'):html.index('<section id="phase1b"')]
    for s in panel["slide"]:
        for layer in ("stromal_immune_frac", "h1_region_pers"):
            for scale in ("cohort", "slide"):
                assert f"http://127.0.0.1:8767/?slide={s}&amp;layer={layer}&amp;scale={scale}" in sheet, (s, layer)
        assert f'alt="H&amp;E {s}"' in sheet
    assert "share-port 8767" in html and "the command it prints on your laptop" in html
    assert ".sock" not in html and "ssh -N" not in html  # no session-specific tunnel command


def test_sources_resolve(tmp_path, monkeypatch):
    (tmp_path / "r.json").write_text(json.dumps({"a": {"0.0": 3, "b": [1, {"c": 2.5}]}, "go": False}))
    (tmp_path / "c.py").write_text('"""doc"""\nX = 50.0\nY = 2 / 3\nT = (25.0, 75.0)\n')
    (tmp_path / "t.csv").write_text("g,m,a,b,n\nx,exact,1,1,2\nx,,1,2,3\ny,adjacent age,2,2,4\n")
    r = sources.resolve
    assert r(tmp_path, "r.json#a.0.0") == 3
    assert r(tmp_path, "r.json#a.b.1.c") == 2.5
    assert r(tmp_path, "r.json#go") is False
    assert r(tmp_path, "r.json#a.missing") is None
    assert r(tmp_path, "nope.json#a") is None
    assert r(tmp_path, "c.py#T.1") == 75.0 and r(tmp_path, "c.py#T.2") is None
    assert r(tmp_path, "c.py#X") == 50.0 and r(tmp_path, "c.py#Y") == pytest.approx(2 / 3)
    assert r(tmp_path, "t.csv#count()") == 3
    assert r(tmp_path, "t.csv#count(g=x)") == 2
    assert r(tmp_path, "t.csv#count(g=x, m=*)") == 1
    assert r(tmp_path, "t.csv#count(a==b)") == 2
    assert r(tmp_path, "t.csv#count(m=adjacent age)") == 1
    assert r(tmp_path, "t.csv#sum(n)") == 9 and r(tmp_path, "t.csv#max(n)") == 4.0
    n = sources.Numbers(tmp_path)
    assert 'data-value="False"' in n.chip("r.json#go") and ">fail<" in n.chip("r.json#go")
    assert "not recorded" in n("r.json#a.missing")


def test_display_hours_are_summed_from_the_logs(tmp_path):
    from report import phase1_sections as p1
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "phase1_display_100_0.out").write_text('{"task": 0, "n_slides": 30, "seconds": 9000.0}\n')  # older run
    (logs / "phase1_display_200_0.out").write_text('noise\n{"task": 0, "n_slides": 30, "seconds": 1800.0}\n')
    (logs / "phase1_display_200_1.out").write_text('{"task": 1, "n_slides": 30, "seconds": 1800}\n')
    (logs / "phase1_display_200_2.out").write_text("killed\n")
    (logs / "phase1_display_refs_300.out").write_text("done\n")
    h = p1._log_hours(tmp_path, p1.DISP_STEPS)
    assert h.startswith("phase1_display: 1.00 h over 2 of 3 tasks of job 200; phase1_display_refs: not recorded")
    assert p1._log_hours(tmp_path, ["phase1_refs_missing"]) is None
