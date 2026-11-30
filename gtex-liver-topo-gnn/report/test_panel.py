"""Tests of the fixed example panels (report/panel.py). Run from the study folder:
.venv/bin/python -m pytest report/test_panel.py -q"""
import pandas as pd
import pytest

from report import panel


def test_phase2_panel_is_three_per_stage_and_reproducible():
    a = panel.draw("phase2")
    b = panel.draw("phase2")
    assert list(a.columns) == ["slide", "stage", "group", "order"]
    assert a.equals(b)
    assert a.groupby("stage").size().to_dict() == {0: 3, 1: 3, 2: 3, 4: 3}
    assert a.slide.is_unique
    splits = pd.read_csv(panel.SPLITS)
    assert set(a.slide) <= set(splits.slide)
    assert sorted(a.order.unique()) == [0, 1, 2]
    assert (a.group == "stage " + a.stage.astype(str)).all()


def test_phase1_panel_counts():
    p = panel.draw("phase1")
    assert list(p.columns) == ["slide", "stage", "group", "order"]
    assert p.groupby("group").size().to_dict() == {"control": 10, "nodular": 10, "non_nodular_fibrosis": 4}
    assert p.slide.is_unique
    assert p.equals(panel.draw("phase1"))
    groups = pd.read_csv(panel.GROUPS)
    assert set(p[p.group == "non_nodular_fibrosis"].slide) == set(groups[groups.group == "non_nodular_fibrosis"].slide)


def test_panel_refuses_overwrite(tmp_path):
    out = tmp_path / "panel_phase2.csv"
    panel.main(["draw", "phase2", "--out", str(out)])
    first = out.read_text()
    with pytest.raises(FileExistsError):
        panel.main(["draw", "phase2", "--out", str(out)])
    assert out.read_text() == first
    panel.main(["draw", "phase2", "--out", str(out), "--redraw"])
    assert out.read_text() == first
