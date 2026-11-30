import numpy as np
import pandas as pd
import pytest

import togl_scores as ts

SLIDES = [f"S{i}" for i in range(10)]
STAGE = {s: float(i % 5) for i, s in enumerate(SLIDES)}


def write_fixture(out, models=("togl", "gfl_values"), sets=("togl", "togl_fm_sym"), drop=()):
    """Splits of 10 slides into 5 folds per repeat, and preds of each model in each set for 3 repeats x 5 folds; the
    pred of slide i in repeat k is i + k / 10 (+ 100 for the second model). ``drop``: (set, file name) not written."""
    (out / "togl").mkdir(parents=True, exist_ok=True)
    splits = [{"slide": s, "repeat": k, "fold": (i + k) % 5} for k in range(3) for i, s in enumerate(SLIDES)]
    pd.DataFrame(splits).to_csv(out / "togl" / "splits.csv", index=False)
    for name in sets:
        (out / name / "preds").mkdir(parents=True, exist_ok=True)
        for m, model in enumerate(models):
            for k in range(3):
                for f in range(5):
                    file = f"{model}_r{k}_f{f}.csv"
                    if (name, file) in drop:
                        continue
                    rows = [{"slide": s, "y": STAGE[s], "pred": i + k / 10 + 100 * m}
                            for i, s in enumerate(SLIDES) if (i + k) % 5 == f]
                    pd.DataFrame(rows).to_csv(out / name / "preds" / file, index=False)


def test_scores_table_has_one_row_per_slide_and_model(tmp_path):
    write_fixture(tmp_path)
    table = ts.scores(tmp_path)
    assert list(table.columns) == ["slide", "variant", "run", "model", "stage", "fold_r0", "pred_mean", "pred_r0",
                                   "pred_r1", "pred_r2"]
    assert len(table) == 2 * 2 * len(SLIDES)
    assert not table.duplicated(["slide", "variant", "run", "model"]).any()
    assert set(zip(table["variant"], table["run"])) == {("comp", "oneway"), ("fm", "sym")}
    assert set(table["model"]) == {"togl", "gfl_values"}
    np.testing.assert_allclose(table["pred_mean"], table[["pred_r0", "pred_r1", "pred_r2"]].mean(axis=1))
    row = table.set_index(["slide", "variant", "run", "model"]).loc[("S3", "fm", "sym", "gfl_values")]
    np.testing.assert_allclose([row.pred_r0, row.pred_r1, row.pred_r2, row.pred_mean], [103.0, 103.1, 103.2, 103.1])
    assert row.stage == STAGE["S3"] and row.fold_r0 == 3


def test_incomplete_model_is_left_out(tmp_path):
    write_fixture(tmp_path, drop={("togl_fm_sym", "gfl_values_r2_f4.csv")})
    (tmp_path / "togl_fm_sym" / "preds" / "notes.txt").write_text("not a pred file")
    table = ts.scores(tmp_path)
    kept = set(zip(table["variant"], table["run"], table["model"]))
    assert kept == {("comp", "oneway", "togl"), ("comp", "oneway", "gfl_values"), ("fm", "sym", "togl")}


def test_main_writes_scores_csv(tmp_path):
    write_fixture(tmp_path)
    ts.main(["--out", str(tmp_path)])
    table = pd.read_csv(tmp_path / "scores.csv")
    assert len(table) == 4 * len(SLIDES)


def test_conflicting_stage_is_refused(tmp_path):
    write_fixture(tmp_path)
    path = tmp_path / "togl" / "preds" / "togl_r1_f0.csv"
    pd.read_csv(path).assign(y=9.0).to_csv(path, index=False)
    with pytest.raises(ValueError, match="stage"):
        ts.scores(tmp_path)
