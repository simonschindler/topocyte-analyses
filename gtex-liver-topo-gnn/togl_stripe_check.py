"""Scan-stripe check of the Virchow2 TOGL filtrations (2026-11-30): share of each map's variance explained by image
column vs row (every 5th slide), and the dominant period of the column profile of the v2-regularised maps.

    .venv/bin/python togl_stripe_check.py              # one-way runs (out/togl_fm)  -> out/togl_stripe_check.csv
    TOGL_SYM=1 .venv/bin/python togl_stripe_check.py   # symmetrised (out/togl_fm_sym) -> out/togl_stripe_check_sym.csv

The CSV has one row per set of maps ("PC1-4 raw": the first four embedding PCs themselves, then each exported model):
n_slides, n_maps, r2_col_median, r2_row_median (median over slides and filtrations of the R² of the map on image
column / row), stripe_share (share of maps with r2_col > 0.5), and, for togl_regv2 only, the dominant period of the
column profile in tiles (median, 25th and 75th percentile) and its median in µm (112 µm tiles). The same numbers are
printed. Report: report/phase2_sections.py.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SYM = os.environ.get("TOGL_SYM", "0") == "1"
G = HERE / "out" / "togl_fm"  # graphs
FM = HERE / "out" / ("togl_fm_sym" if SYM else "togl_fm")  # TOGL_SYM=1: symmetrised runs
CSV = HERE / "out" / ("togl_stripe_check_sym.csv" if SYM else "togl_stripe_check.csv")
TILE_UM = 112
SETS = (("togl", "filtrations"), ("togl_regstrong", "filtrations_togl_regstrong"),
        ("togl_regv2", "filtrations_togl_regv2"), ("gfl", "filtrations_gfl"),
        ("gfl_h01", "filtrations_gfl_h01"))


def r2(v, key):
    df = pd.DataFrame({"v": v, "k": key})
    m = df.groupby("k")["v"].transform("mean")
    return 1 - ((df.v - m) ** 2).sum() / ((df.v - df.v.mean()) ** 2).sum()


def col_row(g):
    o = {int(r[0]): (r[1], r[2]) for r in g["origin"]}
    ox = np.array([o[int(t)][0] for t in g["tissue"]])
    oy = np.array([o[int(t)][1] for t in g["tissue"]])
    col = np.round((ox / 226.0) + g["ij"][:, 1]).astype(int)
    row = np.round((oy / 226.0) + g["ij"][:, 0]).astype(int)
    return col, row


def main():
    slides = sorted(p.stem for p in (FM / "filtrations_togl_regv2").glob("*.npz"))[::5]
    rows = []
    for s in slides:
        g = np.load(G / "graphs" / f"{s}.npz")
        col, row = col_row(g)
        sets = {"PC1-4 raw": g["x"][:, :4]}
        for name, sub in SETS:
            if (FM / sub / f"{s}.npz").exists():
                sets[name] = np.load(FM / sub / f"{s}.npz")["F"]
        for name, F in sets.items():
            for j in range(F.shape[1]):
                rows.append({"set": name, "slide": s, "j": j, "r2_col": r2(F[:, j], col), "r2_row": r2(F[:, j], row)})
    d = pd.DataFrame(rows)
    # periodicity of the column profile of the v2 maps
    per = []
    for s in slides:
        g = np.load(G / "graphs" / f"{s}.npz")
        F = np.load(FM / "filtrations_togl_regv2" / f"{s}.npz")["F"]
        col, _ = col_row(g)
        col = col - col.min()
        for j in range(F.shape[1]):
            prof = np.bincount(col, F[:, j]) / np.maximum(np.bincount(col), 1)
            prof = prof - prof.mean()
            p = np.abs(np.fft.rfft(prof)) ** 2
            fr = np.fft.rfftfreq(len(prof))
            k = 1 + np.argmax(p[1:])
            per.append(1 / fr[k])
    per = np.array(per)
    out = d.groupby("set", sort=False).agg(n_slides=("slide", "nunique"), n_maps=("r2_col", "size"),
                                           r2_col_median=("r2_col", "median"), r2_row_median=("r2_row", "median"))
    out["stripe_share"] = d.assign(stripe=d.r2_col > 0.5).groupby("set", sort=False)["stripe"].mean()
    for c in ("period_median_tiles", "period_q25_tiles", "period_q75_tiles", "period_median_um"):
        out[c] = np.nan
    q25, q75 = np.percentile(per, [25, 75])
    out.loc["togl_regv2", ["period_median_tiles", "period_q25_tiles", "period_q75_tiles", "period_median_um"]] = [
        np.median(per), q25, q75, np.median(per) * TILE_UM]
    out = out.reset_index()
    out.to_csv(CSV, index=False)
    print(len(slides), "slides;", "symmetrised" if SYM else "one-way", "->", CSV)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
