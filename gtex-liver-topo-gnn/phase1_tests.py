"""Phase 1 tests 1-8 and the go/no-go (prompt 4.5, 4.7), from out/phase1/ (phase1_run.py, phase1_alpha.py).

Settings and the go/no-go readings: phase1_config.py, fixed before this ran. Writes out/phase1/results.json and
out/phase1/results.md (aggregates only; per-slide tables stay in out/phase1/).

Matched sets (one nodular case and its two controls) are the unit of bootstrap resampling and of CV folds.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import phase1_config as cfg

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "phase1"
SCALAR_BASELINES = ["share_stromal_immune", "share_stromal", "share_immune", "cell_density_per_mm2", "morans_i",
                    "n_islands_per_mm2", "nb_entropy", "nb_kl", "nb_homotypic_excess"]
FPCA_MODELS = [("h0_none", 0, "none"), ("h1_none", 1, "none"), ("h0_cosine", 0, "cosine"), ("h1_cosine", 1, "cosine")]


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    s = pd.concat(pd.read_csv(f) for f in sorted((OUT / "stats").glob("stats_*.csv"))).set_index("slide")
    s["n_islands_per_mm2"] = s["n_islands"] / s["tissue_mm2"]
    g = pd.read_csv(HERE / "phase1_groups.csv")
    g["set"] = np.where(g["group"] == "nodular", g["slide"], g["matched_to"])
    o = pd.read_csv(HERE / "phase1_ordinal.csv")
    return s, g, o


def auroc(y, x) -> float:
    return float(roc_auc_score(y, x))


def matched(g: pd.DataFrame) -> pd.DataFrame:
    return g[g["group"].isin(["nodular", "control"])].assign(y=lambda d: (d["group"] == "nodular").astype(int))


def boot_sets(d: pd.DataFrame, fn, n=cfg.N_BOOT, seed=cfg.SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sets = d["set"].unique()
    by = {k: v for k, v in d.groupby("set")}
    vals = []
    for _ in range(n):
        b = pd.concat([by[k] for k in rng.choice(sets, len(sets))])
        if b["y"].nunique() == 2:
            vals.append(fn(b))
    a = (1 - cfg.T1_CI_LEVEL) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def cv_predict(d: pd.DataFrame, features: list[str], repeats=cfg.CV_REPEATS, seed=cfg.SEED) -> np.ndarray:
    """Out-of-fold probabilities averaged over repeats of 5-fold CV by matched set (sets shuffled per repeat)."""
    rng = np.random.default_rng(seed)
    pred = np.zeros(len(d))
    X, y = d[features].to_numpy(float), d["y"].to_numpy()
    for _ in range(repeats):
        relabel = {k: rng.random() for k in d["set"].unique()}
        groups = d["set"].map(relabel).rank(method="dense").to_numpy()
        for tr, te in GroupKFold(5).split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
            pred[te] += m.predict_proba(X[te])[:, 1]
    return pred / repeats


def lrt(d: pd.DataFrame, base: list[str], extra: list[str]) -> dict:
    z = lambda cols: sm.add_constant((d[cols] - d[cols].mean()) / d[cols].std())  # noqa: E731
    m0 = sm.Logit(d["y"], z(base)).fit(disp=0)
    m1 = sm.Logit(d["y"], z(base + extra)).fit(disp=0)
    stat = 2 * (m1.llf - m0.llf)
    return {"lr_stat": float(stat), "p": float(stats.chi2.sf(stat, len(extra))),
            "coef_added": float(m1.params[extra[0]])}


def fpca_cv(d: pd.DataFrame, repeats=5, seed=cfg.SEED) -> dict:
    """CV AUROC of logistic regression on Betti-curve fPCA scores, the fPCA fitted on the training folds only."""
    import topocyte as tc

    res = {}
    for slide in d["slide"]:
        z = np.load(OUT / "alpha" / f"{slide}.npz")
        res[slide] = tc.ph.PersistenceResult(diagrams={0: z["h0"], 1: z["h1"]}, params={})
    rng = np.random.default_rng(seed)
    y = d["y"].to_numpy()
    preds = {name: np.zeros(len(d)) for name in ["all"] + [m[0] for m in FPCA_MODELS]}
    for _ in range(repeats):
        relabel = {k: rng.random() for k in d["set"].unique()}
        groups = d["set"].map(relabel).rank(method="dense").to_numpy()
        for tr, te in GroupKFold(5).split(y, y, groups):
            train = [res[s] for s in d["slide"].iloc[tr]]
            test = [res[s] for s in d["slide"].iloc[te]]
            blocks_tr, blocks_te = [], []
            for name, dim, norm in FPCA_MODELS:
                f = tc.ph.FPCA(dim=dim, n_components=cfg_n_components(), normalization=norm, n_jobs=-1).fit(train)
                a, b = f.transform(train), f.transform(test)
                blocks_tr.append(a), blocks_te.append(b)
                m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(a, y[tr])
                preds[name][te] += m.predict_proba(b)[:, 1]
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(np.hstack(blocks_tr), y[tr])
            preds["all"][te] += m.predict_proba(np.hstack(blocks_te))[:, 1]
    return {name: auroc(y, p / repeats) for name, p in preds.items()}


def cfg_n_components() -> int:
    return 9  # the earlier studies' N_COMPONENTS


def jonckheere(x: np.ndarray, groups: np.ndarray, n_perm=10_000, seed=cfg.SEED) -> tuple[float, float]:
    """Jonckheere-Terpstra statistic for an increasing trend over ordered groups, one-sided permutation p."""
    levels = np.sort(np.unique(groups))

    def jt(v):
        total = 0.0
        for i, a in enumerate(levels):
            for b in levels[i + 1:]:
                xa, xb = v[groups == a], v[groups == b]
                total += (xa[:, None] < xb[None, :]).sum() + 0.5 * (xa[:, None] == xb[None, :]).sum()
        return total

    obs = jt(x)
    rng = np.random.default_rng(seed)
    null = np.array([jt(rng.permutation(x)) for _ in range(n_perm)])
    return float(obs), float((1 + (null >= obs).sum()) / (n_perm + 1))


def residual(df: pd.DataFrame, y: str, covariates: list[str], categorical: list[str]) -> np.ndarray:
    X = pd.get_dummies(df[covariates + categorical], columns=categorical, drop_first=True).astype(float)
    return sm.OLS(df[y], sm.add_constant(X)).fit().resid.to_numpy()


def null_rates(slides: pd.DataFrame, kind: str, stat_index: int = 0) -> dict:
    out = {}
    for group, d in slides.groupby("group"):
        exceed = []
        for slide in d["slide"]:
            z = np.load(OUT / "nulls" / f"{slide}.npz")
            exceed.append(z["observed"][stat_index] > np.percentile(z[kind][:, stat_index], cfg.NULL_PERCENTILE))
        out[group] = {"n": len(exceed), "rate": float(np.mean(exceed))}
    return out


def test1(d: pd.DataFrame, stat: str) -> dict:
    point = auroc(d["y"], d[stat])
    lo, hi = boot_sets(d, lambda b: auroc(b["y"], b[stat]))
    return {"auroc": point, "ci": [lo, hi]}


def main() -> None:
    s, g, o = load()
    d = matched(g).join(s, on="slide")
    R: dict = {"n": {k: int(v) for k, v in g["group"].value_counts().items()}}

    # Test 1: detection
    t1 = {"primary": test1(d, "primary"), "secondary_n_ge_tau": test1(d, "secondary_n_ge_tau"),
          "primary_no_boundary": test1(d, "primary_no_boundary")}
    complete = d[(d["group"] == "control") | (d["complete_nodule_in_piece"] == "yes")]
    complete = complete[complete["set"].isin(complete.loc[complete["y"] == 1, "set"])]
    t1["primary_complete_nodule_only"] = test1(complete, "primary")
    base = {b: auroc(d["y"], d[b]) for b in SCALAR_BASELINES}
    comp_cols = [c for c in s.columns if c.startswith("comp_")]
    base["composition_vector_cv"] = auroc(d["y"], cv_predict(d, comp_cols))
    base.update({f"fpca_{k}_cv": v for k, v in fpca_cv(d).items()})
    t1["baselines"] = base
    t1["baselines_orientation_free"] = {k: max(v, 1 - v) for k, v in base.items()}
    best = max(t1["baselines_orientation_free"].items(), key=lambda kv: kv[1])
    t1["best_baseline"] = {"name": best[0], "auroc": best[1]}
    t1["pass"] = bool(t1["primary"]["ci"][0] > 0.5 and t1["primary"]["auroc"] >= best[1])
    R["test1"] = t1

    # Test 2: beyond composition
    covs = ["share_stromal_immune", "cell_density_per_mm2", "morans_i"]
    a0 = auroc(d["y"], cv_predict(d, covs))
    a1 = auroc(d["y"], cv_predict(d, covs + ["primary"]))
    t2 = {"cv_auroc_base": a0, "cv_auroc_with_primary": a1, "delta": a1 - a0, **lrt(d, covs, ["primary"])}
    d_age = d.assign(age=d["Age Bracket"].str[:2].astype(int))
    t2["sensitivity_with_age_bracket"] = lrt(d_age, covs + ["age"], ["primary"])
    t2["pass"] = bool(t2["delta"] > 0 and t2["p"] < cfg.T2_ALPHA)
    R["test2"] = t2

    # Tests 3 and 4: nulls (primary statistic)
    groups = g[g["group"].isin(["nodular", "control", "non_nodular_fibrosis"])]
    R["test3_shuffle"] = null_rates(groups, "shuffle")
    R["test4_iaaft"] = null_rates(groups, "iaaft")
    R["test4_plain_phase"] = null_rates(groups, "phase")
    for key in ("test3_shuffle", "test4_iaaft"):
        r = R[key]
        r["pass"] = bool(r["nodular"]["rate"] >= cfg.CLEAR_MAJORITY
                         and r["control"]["rate"] <= cfg.CONTROL_RATE_MAX * r["nodular"]["rate"])

    # Test 5: specificity (descriptive; the contrast group awaits the stage-3 relabelling)
    sp = g[g["group"].isin(["nodular", "non_nodular_fibrosis"])].join(s, on="slide")
    sp = sp.assign(adj=residual(sp, "primary", ["share_stromal_immune"], []))
    R["test5"] = {grp: {"n": len(x), "median_primary": float(x["primary"].median()),
                        "median_adjusted": float(x["adj"].median())} for grp, x in sp.groupby("group")}
    R["test5"]["note"] = "descriptive; contrast group pending Simon's recheck of 12 stage-3 slides"

    # Test 6: dose-response
    od = o[o["include"]].join(s, on="slide").dropna(subset=["primary"])
    jt, p_jt = jonckheere(od["primary"].to_numpy(), od["stage"].to_numpy())
    rho, p_rho = stats.spearmanr(od["stage"], od["primary"])
    adj = residual(od, "primary", ["share_stromal_immune"], ["Hardy Scale"])
    rho_a, p_rho_a = stats.spearmanr(od["stage"], adj)
    medians = od.groupby("stage")["primary"].median()
    R["test6"] = {"n_per_stage": od["stage"].value_counts().sort_index().to_dict(),
                  "median_per_stage": medians.to_dict(), "jt": jt, "p_jt_one_sided": p_jt,
                  "spearman": float(rho), "p_spearman_one_sided": float(p_rho / 2 if rho > 0 else 1 - p_rho / 2),
                  "spearman_adjusted": float(rho_a),
                  "p_spearman_adjusted_one_sided": float(p_rho_a / 2 if rho_a > 0 else 1 - p_rho_a / 2),
                  "medians_non_decreasing": bool(np.all(np.diff(medians.to_numpy()) >= 0))}
    t6 = R["test6"]
    t6["pass"] = bool(t6["p_jt_one_sided"] < cfg.T6_ALPHA and t6["p_spearman_adjusted_one_sided"] < cfg.T6_ALPHA
                      and t6["medians_non_decreasing"])

    # Test 7: persistence vs fixed threshold, and under bin / bandwidth changes
    t7 = {"test1": {}, "test6": {}}
    variants = {"": ("primary", "secondary_n_ge_tau", "n_islands_per_mm2")}
    for v in [f"sigma{x:g}" for x in cfg.SENSITIVITY_SIGMA_UM] + [f"bin{x:g}" for x in cfg.SENSITIVITY_BIN_UM]:
        variants[v] = (f"primary_{v}", f"secondary_{v}", f"islands_{v}")
    for v, cols in variants.items():
        name = v or f"sigma{cfg.SIGMA_UM:g}_bin{cfg.BIN_UM:g}"
        t7["test1"][name] = {c: auroc(d["y"], d[c]) for c in cols}
        t7["test6"][name] = {c: float(stats.spearmanr(od["stage"], od[c])[0]) for c in cols}
    R["test7"] = t7

    # Test 8: negative control (total-density field)
    R["test8"] = {"test1": test1(d, "density_field_h1"),
                  "test2": {"cv_auroc_with_density_h1": auroc(d["y"], cv_predict(d, covs + ["density_field_h1"])),
                            **lrt(d, covs, ["density_field_h1"])}}

    # duality check (prompt 4.3)
    R["duality"] = {"spearman_h1_super_h0_sub": float(stats.spearmanr(s["primary"], s["h0_sublevel_dual"])[0]),
                    "median_ratio": float((s["h0_sublevel_dual"] / s["primary"]).median())}
    R["go"] = bool(R["test1"]["pass"] and R["test2"]["pass"] and R["test3_shuffle"]["pass"]
                   and R["test4_iaaft"]["pass"] and R["test6"]["pass"])
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
