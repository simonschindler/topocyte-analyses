"""Stage-prediction error (MAE) of every Phase 2 model, from the saved out-of-fold predictions.

    python -m report.mae --write        (from the study folder; run by report/mae_compute.sbatch)

MAE = mean over slides of |pred - stage| on the raw prediction (not clipped), then the mean over the 3 repeats.
95% CIs bootstrap the slides: one draw of slide indices is shared by the repeats and, for a paired difference, by
both models (as togl_eval.paired does for Spearman). Writes out/mae/mae.csv, one tidy table the page reads:
kind (overall | stage | paired | reference | incomplete), graph, run, model, other, stage, value, lo, hi, n_slides.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
if str(STUDY) not in sys.path:
    sys.path.insert(0, str(STUDY))

REPEATS = 3
FOLDS = 5
SEED = 20261201
# (graph, run, folder under out/)
RUNS = (("comp", "sym", "togl_sym"), ("fm", "sym", "togl_fm_sym"), ("comp", "oneway", "togl"), ("fm", "oneway", "togl_fm"))
# matched pairs: topological model, its control (delta = model - control; negative = the topological model errs less)
PAIRS = (("togl", "control"), ("togl_regstrong", "control_regstrong"), ("togl_regv2", "control_regv2"),
         ("gfl", "gfl_values"), ("gfl_h01", "gfl_values"), ("gfl_h1", "gfl_values"))
COLUMNS = ["kind", "graph", "run", "model", "other", "stage", "value", "lo", "hi", "n_slides"]


def _aligned(preds: list[pd.DataFrame], index=None) -> tuple[np.ndarray, np.ndarray]:
    """(|error| per repeat x slide, true stage per slide), all repeats on one slide order."""
    index = preds[0].index if index is None else index
    err = np.stack([np.abs(p.loc[index, "pred"].to_numpy(float) - p.loc[index, "y"].to_numpy(float)) for p in preds])
    return err, preds[0].loc[index, "y"].to_numpy(float)


def _draws(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def mae(preds: list[pd.DataFrame]) -> float:
    err, _ = _aligned(preds)
    return float(err.mean(axis=1).mean())


def boot_ci(preds: list[pd.DataFrame], n_boot: int, seed: int) -> tuple[float, float]:
    err, _ = _aligned(preds)
    boots = err[:, _draws(err.shape[1], n_boot, seed)].mean(axis=2).mean(axis=0)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(lo), float(hi)


def per_stage(preds: list[pd.DataFrame]) -> dict[float, float]:
    """MAE among the slides of each true stage present (mean over repeats)."""
    err, y = _aligned(preds)
    return {float(s): float(err[:, y == s].mean(axis=1).mean()) for s in np.unique(y)}


def paired(a: list[pd.DataFrame], b: list[pd.DataFrame], n_boot: int, seed: int) -> tuple[float, float, float]:
    """MAE(a) - MAE(b) with a 95% CI; b is aligned to a's slides by ID, not by row position."""
    index = a[0].index
    ea, _ = _aligned(a, index)
    eb, _ = _aligned(b, index)
    d = ea - eb
    delta = float(d.mean(axis=1).mean())
    boots = d[:, _draws(d.shape[1], n_boot, seed)].mean(axis=2).mean(axis=0)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return delta, float(lo), float(hi)


def _oof(folder: Path, model: str, repeat: int) -> pd.DataFrame | None:
    parts = [folder / f"{model}_r{repeat}_f{f}.csv" for f in range(FOLDS)]
    if not all(p.exists() for p in parts):
        return None
    return pd.concat(pd.read_csv(p) for p in parts).set_index("slide").sort_index()


def load_runs(root: Path) -> dict[tuple[str, str, str], list[pd.DataFrame] | None]:
    """{(graph, run, model): the 3 repeats' out-of-fold predictions (index slide; y, pred), or None if incomplete}.
    The ridge baselines (out/mae/ridge_preds.csv, written by report/mae_ridge.py) count as run "sym" only: they do not
    depend on the edge direction, so they are shown once per graph."""
    root = Path(root)
    out: dict = {}
    for graph, run, name in RUNS:
        folder = root / "out" / name / "preds"
        if not folder.is_dir():
            continue
        models = sorted({m.group(1) for p in folder.glob("*.csv")
                         if (m := re.fullmatch(r"(.+)_r\d+_f\d+\.csv", p.name))})
        for model in models:
            reps = [_oof(folder, model, r) for r in range(REPEATS)]
            out[(graph, run, model)] = None if any(r is None for r in reps) else reps
    ridge = root / "out" / "mae" / "ridge_preds.csv"
    if ridge.exists():
        rp = pd.read_csv(ridge)
        for (graph, model), g in rp.groupby(["graph", "model"], sort=True):
            reps = [g[g["repeat"] == r].set_index("slide")[["y", "pred"]].sort_index() for r in range(REPEATS)]
            out[(graph, "sym", model)] = None if any(r.empty for r in reps) else reps
    return out


def _row(**kw) -> dict:
    return {c: kw.get(c) for c in COLUMNS}


def summary(root: Path, n_boot: int, seed: int = SEED) -> pd.DataFrame:
    runs = load_runs(root)
    rows = []
    for (graph, run, model), reps in runs.items():
        if reps is None:
            rows.append(_row(kind="incomplete", graph=graph, run=run, model=model))
            continue
        lo, hi = boot_ci(reps, n_boot, seed)
        n = len(reps[0])
        rows.append(_row(kind="overall", graph=graph, run=run, model=model, value=mae(reps), lo=lo, hi=hi, n_slides=n))
        _, y = _aligned(reps)
        for s, v in per_stage(reps).items():
            rows.append(_row(kind="stage", graph=graph, run=run, model=model, stage=s, value=v,
                             n_slides=int((y == s).sum())))
    for graph in sorted({g for g, _, _ in runs}):
        complete = [r for (g, run, _), r in sorted(runs.items()) if g == graph and run == "sym" and r is not None]
        if complete:
            y = complete[0][0]["y"].to_numpy(float)
            rows.append(_row(kind="reference", graph=graph, run="sym", model="always stage 0", value=float(y.mean()),
                             n_slides=len(y)))
    for graph, run, _ in RUNS:
        for a, b in PAIRS:
            ra, rb = runs.get((graph, run, a)), runs.get((graph, run, b))
            if ra is not None and rb is not None:
                d, lo, hi = paired(ra, rb, n_boot, seed)
                rows.append(_row(kind="paired", graph=graph, run=run, model=a, other=b, value=d, lo=lo, hi=hi,
                                 n_slides=len(ra[0])))
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="write out/mae/mae.csv")
    args = ap.parse_args()
    import togl_config as cfg
    df = summary(STUDY, n_boot=cfg.N_BOOT, seed=SEED)
    if args.write:
        path = STUDY / "out" / "mae" / "mae.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"{path}: {len(df)} rows")
    print(df[df["kind"].isin(["overall", "reference", "incomplete"])].to_string(index=False))


if __name__ == "__main__":
    main()
