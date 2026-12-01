"""Tests of the MAE summary page (report/build_mae.py). Run from the study folder:
.venv/bin/python -m pytest report/test_build_mae.py -q"""
import fnmatch

import pandas as pd

from report import build_mae, parts

STAMP = {"commit": "abc1234", "dirty": False, "built": "2026-12-01T10:00:00+01:00", "dirty_files": []}


def _frame(ref=0.434263):
    rows = []
    for graph in ("comp", "fm"):
        for run, models in (("sym", ["gin", "togl", "control", "gfl", "gfl_values"]), ("oneway", ["gin", "togl", "control"])):
            for i, m in enumerate(models):
                v = 0.4 + 0.01 * i + (0.1 if graph == "comp" else 0) + (0.02 if run == "oneway" else 0)
                rows.append(dict(kind="overall", graph=graph, run=run, model=m, value=v, lo=v - 0.03, hi=v + 0.03,
                                 n_slides=502))
                for s, n in ((0.0, 418), (1.0, 26), (2.0, 20), (4.0, 38)):
                    rows.append(dict(kind="stage", graph=graph, run=run, model=m, stage=s, value=v + s / 10,
                                     n_slides=n))
        rows.append(dict(kind="overall", graph=graph, run="sym", model="ridge_composition_phase1", value=0.797,
                         lo=0.757, hi=0.836, n_slides=502))
        rows.append(dict(kind="reference", graph=graph, run="sym", model="always stage 0", value=ref, n_slides=502))
        for run in ("sym", "oneway"):
            rows.append(dict(kind="paired", graph=graph, run=run, model="togl", other="control", value=-0.009,
                             lo=-0.026, hi=0.007, n_slides=502))
        rows.append(dict(kind="paired", graph=graph, run="sym", model="gfl", other="gfl_values", value=0.065, lo=0.044,
                         hi=0.088, n_slides=502))
    return pd.DataFrame(rows, columns=["kind", "graph", "run", "model", "other", "stage", "value", "lo", "hi",
                                       "n_slides"])


def test_page_has_three_figures_and_table():
    html = build_mae.render(_frame(), STAMP)
    for fig in ("fig-overall", "fig-stage", "fig-paired"):
        assert f'id="{fig}"' in html
    assert html.count("<svg") >= 4  # figure 1 (one SVG), figure 2 (one SVG), figure 3 (one forest per graph)
    assert "<table" in html


def test_reference_value_from_frame():
    html = build_mae.render(_frame(ref=0.434263), STAMP)
    assert "always predict stage 0 (MAE 0.434)" in html


def test_oneway_labelled_superseded():
    html = build_mae.render(_frame(), STAMP)
    assert "superseded by 4.5" in html


def test_phase1_line_present():
    assert "Phase 1 fitted no stage predictor" in build_mae.render(_frame(), STAMP)


def test_no_typed_numbers():
    df = _frame()
    sel = (df.kind == "overall") & (df.model == "ridge_composition_phase1") & (df.graph == "fm")
    df.loc[sel, "value"] = 0.6789
    cell = '<td class="num">0.679</td>'
    assert cell in build_mae.render(df, STAMP)
    assert cell not in build_mae.render(_frame(), STAMP)


def test_regweak_without_control_is_noted():
    df = _frame()
    df.loc[len(df)] = dict(kind="overall", graph="comp", run="sym", model="togl_regweak", value=0.5, lo=0.47, hi=0.53,
                           n_slides=502)
    assert "no matched control" in build_mae.render(df, STAMP)


def test_incomplete_models_listed():
    df = _frame()
    df.loc[len(df)] = dict(kind="incomplete", graph="fm", run="sym", model="gfl_h1")
    html = build_mae.render(df, STAMP)
    assert "incomplete" in html and "GFL, H1 readout only" in html


def test_not_code_excludes_mae_report():
    pats = [p.split(")", 1)[1] for p in parts.NOT_CODE]
    assert any(fnmatch.fnmatch("gtex-liver-topo-gnn/report_mae.html", p) for p in pats)
    assert any(fnmatch.fnmatch("gtex-liver-topo-gnn/report_mae.html.tmp", p) for p in pats)


def test_stage_colours_one_per_model_across_panels():
    df = _frame()
    df.loc[len(df)] = dict(kind="stage", graph="fm", run="sym", model="ridge_fm_mean", stage=0.0, value=0.5,
                           n_slides=418)
    colours = build_mae.stage_colours(df)
    st = df[(df.kind == "stage") & (df.run == "sym")]
    assert set(colours) == set(st.model)
    assert len(set(colours.values())) == len(colours)  # no two models share a colour


def test_paired_labels_are_short():
    html = build_mae.fig_paired(_frame())
    labels = [build_mae.short_label(m) for m in ("togl", "togl_regstrong", "togl_regv2", "gfl", "gfl_h01", "gfl_h1")]
    assert all(len(lb) <= 20 for lb in labels)
    assert "GIN + TOGL − capacity control" not in html
    assert "matched control" in html


def test_figures_scale_to_column():
    html = build_mae.render(_frame(), STAMP)
    assert html.count('style="width:100%;height:auto"') >= 2


def test_draws_and_missing_stage_come_from_inputs():
    df = _frame()
    df = df[~((df.kind == "stage") & (df.stage == 2.0))]
    html = build_mae.render(df, STAMP, n_boot=123)
    assert "123 draws" in html
    assert "no slides of stage 2 or stage 3" in html or "stages 2 and 3 have no slides" in html


def test_weights_sentence_is_not_a_causal_claim():
    html = build_mae.render(_frame(), STAMP)
    assert "not tested" in html
