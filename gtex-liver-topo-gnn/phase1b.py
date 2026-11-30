"""Phase 1b: Phase 1's tests on a collagen-sensitive field from precomputed VLM tile scores (phase1b_config.py).

  phase1b.py dev                 choose sigma per normalisation, tau and island thresholds on the 12 dev slides
  phase1b.py stats TASK NTASK    per-slide statistics, both normalisations, every non-dev slide with tiles
  phase1b.py nulls TASK NTASK    tile-shuffle and IAAFT nulls of the slides in phase1_groups.csv
  phase1b.py tests               tests 1-8 and the go/no-go, per normalisation

Outputs: out/phase1b/ (gitignored). Each tissue piece is its own 226 px tile lattice; persistence is summed over pieces
and divided by the tissue area (tiles x tile area).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import persistence_compare as pc
import phase1_config as cfg1
import phase1_stats as ps
import phase1_tests as pt
import phase1b_config as cfg
import scar_fields as sf
import vlm_fields as vf

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "phase1b"
TILE_MM2 = (vf.TILE_PX * sf.UM_PER_PX / 1000) ** 2


def slide_scores(slide: str) -> tuple[pd.DataFrame, dict[int, float]]:
    tiles = vf.tile_table(slide)
    return tiles, vf.tile_scores(slide, vf.CANDIDATES[cfg.CANDIDATE])


def normalise(scores: dict[int, float], norm: str) -> dict[int, float]:
    if norm == "raw":
        return scores
    keys = list(scores)
    r = stats.rankdata([scores[k] for k in keys]) - 1
    return dict(zip(keys, r / max(len(keys) - 1, 1)))


def piece_grid(p: vf.Piece) -> sf.Grid:
    return sf.Grid(p.origin_px, vf.TILE_PX, p.field.shape)


def h1_of(pieces: list[vf.Piece], with_regions: bool = False) -> pd.DataFrame:
    out = []
    for p in pieces:
        if np.isfinite(p.field).sum() < 4:
            continue
        h = pc.grid_h1(p.field, piece_grid(p))
        if with_regions:
            h = ps.enclosed_regions(p.field, h, TILE_MM2, boundary_bins=cfg.BOUNDARY_TILES)
        out.append(h.assign(tissue_id=p.tissue_id))
    cols = ["birth", "death", "persistence", "capped", "row", "col", "x_px", "y_px"]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols + ["tissue_id"])


def area_mm2(pieces: list[vf.Piece]) -> float:
    return float(sum(np.isfinite(p.field).sum() for p in pieces) * TILE_MM2)


def summary(pieces: list[vf.Piece], tau: float) -> tuple[float, float]:
    h = h1_of(pieces)
    fin = h[~h["capped"].astype(bool)]
    a = area_mm2(pieces)
    return float(fin["persistence"].sum() / a), float((fin["persistence"] >= tau).sum() / a)


def islands(pieces: list[vf.Piece], threshold: float) -> float:
    n = sum(ps.islands(p.field, threshold, TILE_MM2)["n_islands"] for p in pieces if np.isfinite(p.field).any())
    return n / area_mm2(pieces)


def morans(pieces: list[vf.Piece]) -> float:
    vals = [(ps.morans_i(p.field), np.isfinite(p.field).sum()) for p in pieces if np.isfinite(p.field).sum() >= 4]
    vals = [(m, w) for m, w in vals if np.isfinite(m)]
    return float(np.average([m for m, _ in vals], weights=[w for _, w in vals])) if vals else np.nan


def build(slide: str, norm: str, sigma: float, cache=None) -> list[vf.Piece]:
    tiles, scores = cache or slide_scores(slide)
    return vf.pieces(tiles, normalise(scores, norm), sigma)


def non_dev_slides() -> list[str]:
    dev = set(pd.read_csv(HERE / "dev_set.csv")["slide"])
    with_cells = pd.read_csv(HERE / "recon" / "out" / "cells_per_slide.csv", usecols=["slide"])["slide"]
    return sorted(s for s in with_cells if s not in dev and (vf.TILES / s / "omiclip_tiles_text_similarity.h5ad").exists())


def run_dev() -> None:
    dev = pd.read_csv(HERE / "dev_set.csv")
    y = (dev["group"] == "nodular").astype(int).to_numpy()
    cache = {s: slide_scores(s) for s in dev["slide"]}
    choice = {}
    for norm in cfg.NORMALISATIONS:
        aucs = {}
        for sigma in cfg.SIGMA_TILES_OPTIONS:
            prim = [summary(build(s, norm, sigma, cache[s]), np.inf)[0] for s in dev["slide"]]
            aucs[sigma] = pt.auroc(y, prim)
        best = max(aucs.values())
        sigma = max(s for s, a in aucs.items() if a == best)  # ties go to the larger sigma
        controls = [build(s, norm, sigma, cache[s]) for s in dev.loc[dev["group"] == "control", "slide"]]
        pooled = np.concatenate([p.field[np.isfinite(p.field)] for ps_ in controls for p in ps_])
        lo, hi = np.percentile(pooled, [2, 98])
        tau = cfg.TAU_RANK if norm == "rank" else cfg.TAU_RAW_FRACTION * (hi - lo)
        choice[norm] = {"dev_auroc_by_sigma": aucs, "sigma_tiles": sigma, "tau": float(tau),
                        "island_threshold": float(np.percentile(pooled, cfg.ISLAND_QUANTILE))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev_choice.json").write_text(json.dumps(choice, indent=1))
    print(json.dumps(choice, indent=1))


def choice() -> dict:
    return json.loads((OUT / "dev_choice.json").read_text())


def run_stats(task: int, ntask: int) -> None:
    ch = choice()
    (OUT / "stats").mkdir(parents=True, exist_ok=True)
    (OUT / "classes").mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for slide in pt_chunk(non_dev_slides(), task, ntask):
        cache = slide_scores(slide)
        row = {"slide": slide, "vlm_mean_raw": float(np.mean(list(cache[1].values()))),
               "n_tiles": len(cache[0])}
        for norm in cfg.NORMALISATIONS:
            c = ch[norm]
            pieces = build(slide, norm, c["sigma_tiles"], cache)
            h = h1_of(pieces, with_regions=True)
            h.to_csv(OUT / "classes" / f"{slide}_{norm}.csv.gz", index=False)
            a = area_mm2(pieces)
            fin = h[~h["capped"].astype(bool)]
            big = fin[fin["persistence"] >= c["tau"]]
            row.update({
                f"{norm}_primary": float(fin["persistence"].sum() / a),
                f"{norm}_primary_no_boundary": float(fin.loc[~fin["touches_boundary"].astype(bool), "persistence"].sum() / a),
                f"{norm}_secondary": len(big) / a,
                f"{norm}_median_enclosed_mm2": float(big["enclosed_mm2"].median()) if len(big) else np.nan,
                f"{norm}_h0_dual": sum(ps.h0_sublevel_total(p.field) for p in pieces if np.isfinite(p.field).sum() >= 4) / a,
                f"{norm}_islands": islands(pieces, c["island_threshold"]),
                f"{norm}_morans_i": morans(pieces),
            })
            for sigma in cfg.SENSITIVITY_SIGMA_TILES:
                v = build(slide, norm, sigma, cache)
                p_, s_ = summary(v, c["tau"])
                row[f"{norm}_primary_sigma{sigma:g}"], row[f"{norm}_secondary_sigma{sigma:g}"] = p_, s_
                row[f"{norm}_islands_sigma{sigma:g}"] = islands(v, c["island_threshold"])
        row["vlm_morans_i"] = row["raw_morans_i"]
        rows.append(row)
        print(f"{slide} {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "stats" / f"stats_{task:03d}.csv", index=False)


def pt_chunk(items, task, ntask):
    return [x for i, x in enumerate(items) if i % ntask == task]


def run_nulls(task: int, ntask: int) -> None:
    ch = choice()
    (OUT / "nulls").mkdir(parents=True, exist_ok=True)
    groups = pd.read_csv(HERE / "phase1_groups.csv")
    t0 = time.time()
    for slide in pt_chunk(sorted(groups["slide"]), task, ntask):
        tiles, scores = slide_scores(slide)
        rng = np.random.default_rng(cfg1.SEED + int.from_bytes(slide.encode()[-8:], "little") % 1_000_000)
        out = {}
        for norm in cfg.NORMALISATIONS:
            c = ch[norm]
            base = normalise(scores, norm)
            pieces = vf.pieces(tiles, base, c["sigma_tiles"])
            out[f"{norm}_observed"] = np.array(summary(pieces, c["tau"]))
            shuffles = []
            for _ in range(cfg.N_NULL):
                shuffled = {}
                for _, t in tiles.groupby("tissue_id"):
                    ids = t["tile_id"].astype(int).to_numpy()
                    vals = np.array([base.get(i, np.nan) for i in ids])
                    shuffled.update(zip(ids, rng.permutation(vals)))
                shuffles.append(summary(vf.pieces(tiles, shuffled, c["sigma_tiles"]), c["tau"]))
            out[f"{norm}_shuffle"] = np.array(shuffles)
            iaaft = []
            for _ in range(cfg.N_NULL):
                sur = [vf.Piece(p.tissue_id, p.origin_px,
                                ps.iaaft_surrogate(p.field, rng) if np.isfinite(p.field).sum() >= 4 else p.field)
                       for p in pieces]
                iaaft.append(summary(sur, c["tau"]))
            out[f"{norm}_iaaft"] = np.array(iaaft)
        np.savez(OUT / "nulls" / f"{slide}.npz", **out)
        print(f"{slide} {time.time() - t0:.0f}s", flush=True)


def null_rates(slides: pd.DataFrame, norm: str, kind: str) -> dict:
    out = {}
    for group, d in slides.groupby("group"):
        ex = []
        for slide in d["slide"]:
            f = OUT / "nulls" / f"{slide}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            ex.append(z[f"{norm}_observed"][0] > np.percentile(z[f"{norm}_{kind}"][:, 0], cfg1.NULL_PERCENTILE))
        out[group] = {"n": len(ex), "rate": float(np.mean(ex)) if ex else np.nan}
    out["pass"] = bool(out["nodular"]["rate"] >= cfg1.CLEAR_MAJORITY
                       and out["control"]["rate"] <= cfg1.CONTROL_RATE_MAX * out["nodular"]["rate"])
    return out


def run_tests() -> None:
    s1, g, o = pt.load()
    s = pd.concat(pd.read_csv(f) for f in sorted((OUT / "stats").glob("stats_*.csv"))).set_index("slide")
    s = s.join(s1[["primary", "share_stromal_immune", "cell_density_per_mm2"]].rename(columns={"primary": "phase1_primary"}))
    p1 = json.loads((HERE / "out" / "phase1" / "results.json").read_text())
    d_all = pt.matched(g).join(s, on="slide")
    missing = d_all[d_all["raw_primary"].isna()]["set"].unique()
    d = d_all[~d_all["set"].isin(missing)]  # a matched set without tiles drops out whole
    R = {"n_sets_dropped_no_tiles": len(missing), "n": d["group"].value_counts().to_dict(), "choice": choice()}
    for norm in cfg.NORMALISATIONS:
        P = f"{norm}_primary"
        r: dict = {}
        base = dict(p1["test1"]["baselines"])  # same slides and labels: Phase 1's baselines carry over
        if missing.size:
            base = {}  # unless sets dropped out; then only the baselines recomputed here are compared
        for b in ("phase1_primary", "vlm_mean_raw", "vlm_morans_i", f"{norm}_islands", "share_stromal_immune"):
            base[b] = pt.auroc(d["y"], d[b])
        free = {k: max(v, 1 - v) for k, v in base.items()}
        best = max(free.items(), key=lambda kv: kv[1])
        t1 = {"primary": pt.test1(d, P), "secondary": pt.test1(d, f"{norm}_secondary"),
              "primary_no_boundary": pt.test1(d, f"{norm}_primary_no_boundary"), "baselines": base,
              "best_baseline": {"name": best[0], "auroc": best[1]}}
        t1["pass"] = bool(t1["primary"]["ci"][0] > 0.5 and t1["primary"]["auroc"] >= best[1])
        r["test1"] = t1
        covs = list(cfg.TEST2_COVARIATES)
        a0, a1 = pt.auroc(d["y"], pt.cv_predict(d, covs)), pt.auroc(d["y"], pt.cv_predict(d, covs + [P]))
        r["test2"] = {"cv_auroc_base": a0, "cv_auroc_with_primary": a1, "delta": a1 - a0, **pt.lrt(d, covs, [P])}
        r["test2"]["pass"] = bool(r["test2"]["delta"] > 0 and r["test2"]["p"] < cfg1.T2_ALPHA)
        grp = g[g["group"].isin(["nodular", "control", "non_nodular_fibrosis"]) & ~g["set"].isin(missing)]
        r["test3_tile_shuffle"] = null_rates(grp, norm, "shuffle")
        r["test4_iaaft"] = null_rates(grp, norm, "iaaft")
        sp = g[g["group"].isin(["nodular", "non_nodular_fibrosis"])].join(s, on="slide").dropna(subset=[P])
        sp = sp.assign(adj=pt.residual(sp, P, ["vlm_mean_raw"], []))
        r["test5"] = {k: {"n": len(x), "median": float(x[P].median()), "median_adjusted": float(x["adj"].median())}
                      for k, x in sp.groupby("group")}
        od = o[o["include"]].join(s, on="slide").dropna(subset=[P])
        jt, p_jt = pt.jonckheere(od[P].to_numpy(), od["stage"].to_numpy())
        adj = pt.residual(od, P, ["vlm_mean_raw", "share_stromal_immune"], ["Hardy Scale"])
        rho_a, p_a = stats.spearmanr(od["stage"], adj)
        med = od.groupby("stage")[P].median()
        r["test6"] = {"n_per_stage": od["stage"].value_counts().sort_index().to_dict(), "median_per_stage": med.to_dict(),
                      "p_jt_one_sided": p_jt, "spearman": float(stats.spearmanr(od["stage"], od[P])[0]),
                      "spearman_adjusted": float(rho_a),
                      "p_spearman_adjusted_one_sided": float(p_a / 2 if rho_a > 0 else 1 - p_a / 2),
                      "medians_non_decreasing": bool(np.all(np.diff(med.to_numpy()) >= 0))}
        r["test6"]["pass"] = bool(p_jt < cfg1.T6_ALPHA and r["test6"]["p_spearman_adjusted_one_sided"] < cfg1.T6_ALPHA
                                  and r["test6"]["medians_non_decreasing"])
        r["test7"] = {f"sigma{x:g}": {k: pt.auroc(d["y"], d[f"{norm}_{k}_sigma{x:g}"])
                                      for k in ("primary", "secondary", "islands")}
                      for x in cfg.SENSITIVITY_SIGMA_TILES}
        r["test7"]["test6_spearman"] = {c: float(stats.spearmanr(od["stage"], od[c])[0])
                                        for c in (P, f"{norm}_secondary", f"{norm}_islands")}
        r["test8"] = p1["test8"]  # the density field is the same as in Phase 1
        r["duality_spearman"] = float(stats.spearmanr(s[P], s[f"{norm}_h0_dual"])[0])
        r["go"] = bool(t1["pass"] and r["test2"]["pass"] and r["test3_tile_shuffle"]["pass"]
                       and r["test4_iaaft"]["pass"] and r["test6"]["pass"])
        R[norm] = r
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "dev":
        run_dev()
    elif mode == "stats":
        run_stats(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "nulls":
        run_nulls(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "tests":
        run_tests()
