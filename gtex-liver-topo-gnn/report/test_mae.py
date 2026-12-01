"""Tests of the MAE summary computation (report/mae.py). Run from the study folder:
.venv/bin/python -m pytest report/test_mae.py -q"""
import numpy as np
import pandas as pd
import pytest

from report import mae

SLIDES = [f"S{i}" for i in range(6)]
STAGE = [0.0, 0.0, 0.0, 1.0, 4.0, 4.0]


def _frame(pred, slides=SLIDES, y=STAGE):
    return pd.DataFrame({"y": y, "pred": pred}, index=pd.Index(slides, name="slide"))


def _write_fixture(root, models=("gin", "togl", "control"), run_dir="togl_sym", fold_of=lambda i: i % 5):
    """Preds of each model for 3 repeats x 5 folds in out/<run_dir>/preds, plus out/mae/ridge_preds.csv."""
    rng = np.random.default_rng(0)
    preds = root / "out" / run_dir / "preds"
    preds.mkdir(parents=True)
    for m in models:
        for r in range(3):
            p = np.array(STAGE) + rng.normal(0, 0.5, len(STAGE))
            df = pd.DataFrame({"slide": SLIDES, "y": STAGE, "pred": p})
            for f in range(5):
                df[[fold_of(i) == f for i in range(len(SLIDES))]].to_csv(preds / f"{m}_r{r}_f{f}.csv", index=False)
    rows = []
    for graph in ("comp", "fm"):
        for r in range(3):
            for s, y in zip(SLIDES, STAGE):
                rows.append({"graph": graph, "model": "ridge_composition_phase1", "repeat": r, "slide": s, "y": y,
                             "pred": y + 0.1})
    (root / "out" / "mae").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(root / "out" / "mae" / "ridge_preds.csv", index=False)


def test_mae_uses_raw_predictions():
    assert mae.mae([_frame([-1, 0.5], slides=["a", "b"], y=[0.0, 0.0])]) == pytest.approx(0.75)


def test_mae_means_over_repeats():
    y = [0.0, 0.0]
    reps = [_frame([v, v], slides=["a", "b"], y=y) for v in (0.5, 1.0, 1.5)]
    assert mae.mae(reps) == pytest.approx(1.0)


def test_boot_ci_contains_estimate_and_is_reproducible():
    reps = [_frame(np.array(STAGE) + d) for d in (0.3, -0.2, 0.5)]
    lo, hi = mae.boot_ci(reps, n_boot=500, seed=1)
    assert lo <= mae.mae(reps) <= hi
    assert (lo, hi) == mae.boot_ci(reps, n_boot=500, seed=1)


def test_per_stage_lists_present_stages_only():
    reps = [_frame(np.array(STAGE) + 0.5)]
    out = mae.per_stage(reps)
    assert set(out) == {0.0, 1.0, 4.0}
    assert out[4.0] == pytest.approx(0.5)


def test_paired_aligns_on_slide():
    a = [_frame(np.array(STAGE) + d) for d in (0.3, -0.2, 0.5)]
    b = [x.sample(frac=1, random_state=3) for x in a]
    assert mae.paired(a, b, n_boot=200, seed=1) == (0.0, 0.0, 0.0)


def test_incomplete_model_is_flagged(tmp_path):
    _write_fixture(tmp_path)
    (tmp_path / "out" / "togl_sym" / "preds" / "togl_r2_f4.csv").unlink()
    df = mae.summary(tmp_path, n_boot=100, seed=1)
    sel = (df["model"] == "togl") & (df["graph"] == "comp") & (df["run"] == "sym")
    assert set(df.loc[sel, "kind"]) == {"incomplete"}
    assert ((df["model"] == "gin") & (df["kind"] == "overall")).any()


def test_ridge_once_per_graph(tmp_path):
    _write_fixture(tmp_path)
    df = mae.summary(tmp_path, n_boot=100, seed=1)
    ridge = df[(df["kind"] == "overall") & df["model"].str.startswith("ridge")]
    assert ridge.groupby(["graph", "model"]).size().max() == 1
    assert set(ridge["graph"]) == {"comp", "fm"}


def test_reference_is_mean_stage(tmp_path):
    _write_fixture(tmp_path)
    df = mae.summary(tmp_path, n_boot=100, seed=1)
    ref = df[(df["kind"] == "reference") & (df["graph"] == "comp")]
    assert len(ref) == 1
    assert ref["value"].iloc[0] == pytest.approx(np.mean(STAGE))


def test_paired_rows_for_matched_controls(tmp_path):
    _write_fixture(tmp_path)
    df = mae.summary(tmp_path, n_boot=100, seed=1)
    pr = df[df["kind"] == "paired"]
    assert list(zip(pr["model"], pr["other"])) == [("togl", "control")]
