"""Evaluate the minimal TOGL benchmark (togl_config.py): out-of-fold predictions of every model and repeat, the ridge
baseline on the same splits, paired bootstrap differences. Writes out/togl/results.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import togl_config as cfg

HERE = Path(__file__).resolve().parent
OUT = cfg.OUT


def oof(model: str, repeat: int, out=OUT) -> pd.DataFrame | None:
    parts = [out / "preds" / f"{model}_r{repeat}_f{f}.csv" for f in range(cfg.FOLDS)]
    if not all(p.exists() for p in parts):
        return None
    return pd.concat(pd.read_csv(p) for p in parts).set_index("slide").sort_index()


def ridge_oof(repeat: int, splits: pd.DataFrame, stats_: pd.DataFrame) -> pd.DataFrame:
    comp = [c for c in stats_.columns if c.startswith("comp_")] + ["primary"]
    sp = splits[splits["repeat"] == repeat].set_index("slide")
    X = stats_.loc[sp.index, comp].to_numpy()
    y = stats_.loc[sp.index, "stage"].to_numpy()
    pred = np.zeros(len(y))
    for f in range(cfg.FOLDS):
        te = (sp["fold"] == f).to_numpy()
        counts = {v: (y[~te] == v).sum() for v in np.unique(y[~te])}
        w = np.array([len(y[~te]) / (len(counts) * counts[v]) for v in y[~te]])
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[~te], y[~te], ridge__sample_weight=w)
        pred[te] = m.predict(X[te])
    return pd.DataFrame({"y": y, "pred": pred}, index=sp.index).sort_index()


def ridge_fm_oof(repeat: int, splits: pd.DataFrame) -> pd.DataFrame:
    """Linear probe: ridge on the slide-mean of the node features (embedding PCs), same splits and stage weights."""
    sp = splits[splits["repeat"] == repeat].set_index("slide").sort_index()
    X, y = [], []
    for s in sp.index:
        z = np.load(cfg.GRAPHS / f"{s}.npz")
        X.append(z["x"].mean(0))
        y.append(float(z["y"]))
    X, y = np.array(X), np.array(y)
    pred = np.zeros(len(y))
    for f in range(cfg.FOLDS):
        te = (sp["fold"] == f).to_numpy()
        counts = {v: (y[~te] == v).sum() for v in np.unique(y[~te])}
        w = np.array([len(y[~te]) / (len(counts) * counts[v]) for v in y[~te]])
        m = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X[~te], y[~te], ridge__sample_weight=w)
        pred[te] = m.predict(X[te])
    return pd.DataFrame({"y": y, "pred": pred}, index=sp.index)


def metrics(df: pd.DataFrame, nod: list[str], ctl: list[str]) -> dict:
    sub = df.loc[nod + ctl]
    return {"spearman": float(stats.spearmanr(df["y"], df["pred"])[0]),
            "auroc_stage4_vs_0": float(roc_auc_score(df.loc[df["y"].isin([0, 4]), "y"] == 4,
                                                     df.loc[df["y"].isin([0, 4]), "pred"])),
            "auroc_nodular_vs_matched": float(roc_auc_score([1] * len(nod) + [0] * len(ctl), sub["pred"]))}


def paired(a: list[pd.DataFrame], b: list[pd.DataFrame], seed=cfg.SEED) -> dict:
    """Spearman(a) - Spearman(b), averaged over repeats; 95% bootstrap CI resampling slides (same draw per repeat)."""
    idx = a[0].index
    diff = np.mean([stats.spearmanr(x["y"], x["pred"])[0] - stats.spearmanr(y["y"], y["pred"])[0] for x, y in zip(a, b)])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(cfg.N_BOOT):
        s = rng.choice(len(idx), len(idx))
        boots.append(np.mean([stats.spearmanr(x["y"].to_numpy()[s], x["pred"].to_numpy()[s])[0]
                              - stats.spearmanr(y["y"].to_numpy()[s], y["pred"].to_numpy()[s])[0] for x, y in zip(a, b)]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"delta_spearman": float(diff), "ci": [float(lo), float(hi)]}


def main() -> None:
    splits = pd.read_csv(cfg.SPLITS)
    st = pd.concat(pd.read_csv(f) for f in sorted((HERE / "out" / "phase1" / "stats").glob("stats_*.csv"))).set_index("slide")
    o = pd.read_csv(HERE / "phase1_ordinal.csv").set_index("slide")
    st = st.join(o["stage"])
    g = pd.read_csv(HERE / "phase1_groups.csv")
    nod = sorted(g.loc[g["group"] == "nodular", "slide"])
    ctl = sorted(g.loc[g["group"] == "control", "slide"])
    preds = {m: [oof(m, r) for r in range(cfg.REPEATS)] for m in cfg.MODELS + cfg.REG_MODELS + cfg.REG2_MODELS + cfg.GFL_MODELS + cfg.GFL_H1_MODELS}
    preds["ridge_composition_phase1"] = [ridge_oof(r, splits, st) for r in range(cfg.REPEATS)]
    if cfg.VARIANT == "fm":
        preds["ridge_fm_mean"] = [ridge_fm_oof(r, splits) for r in range(cfg.REPEATS)]
    R = {"complete_runs": {m: sum(p is not None for p in v) for m, v in preds.items()}}
    R["metrics"] = {}
    for m, ps in preds.items():
        ok = [p for p in ps if p is not None]
        if not ok:
            continue
        per = [metrics(p, nod, ctl) for p in ok]
        R["metrics"][m] = {k: {"mean": float(np.mean([x[k] for x in per])), "per_repeat": [x[k] for x in per]}
                           for k in per[0]}
    if cfg.VARIANT != "comp":  # the same models on the composition grid graphs, same splits
        for m in cfg.MODELS:
            preds[f"{m}_comp"] = [oof(m, r, cfg.OUT_COMP) for r in range(cfg.REPEATS)]
    full = {m: ps for m, ps in preds.items() if all(p is not None for p in ps)}
    R["paired"] = {}
    for a, b in (("togl", "gin"), ("togl", "control"), ("control", "gin"), ("togl", "ridge_composition_phase1"),
                 ("gin", "ridge_composition_phase1"), ("togl", "togl_comp"), ("gin", "gin_comp"),
                 ("togl", "ridge_fm_mean"), ("gin", "ridge_fm_mean"),
                 ("togl_regweak", "togl"), ("togl_regstrong", "togl"), ("togl_regstrong", "gin"),
                 ("togl_regstrong", "control_regstrong"), ("control_regstrong", "control"),
                 ("togl_regv2", "togl"), ("togl_regv2", "gin"), ("togl_regv2", "control_regv2"),
                 ("control_regv2", "control"),
                 ("gfl", "gfl_values"), ("gfl", "gin"), ("gfl", "ridge_composition_phase1"), ("gfl", "ridge_fm_mean"),
                 ("gfl_values", "gin"),
                 ("gfl_h01", "gfl"), ("gfl_h01", "gfl_values"), ("gfl_h1", "gfl_values"), ("gfl_h01", "gin"),
                 ("gfl_h01", "ridge_composition_phase1"), ("gfl_h01", "ridge_fm_mean")):
        if a in full and b in full:
            R["paired"][f"{a}_minus_{b}"] = paired(full[a], full[b])
    (OUT / "results.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
