"""Viewer layers and a cell-type summary of the TOGL filtrations learned on Virchow2 tile embeddings (variant "fm").

Per slide, written to out/togl_fm/viewer/<slide>/ (fields.json + PNGs), each slide showing the repeat-0 fold model
that held it out (togl_train.py export with TOGL_VARIANT=fm):
- ``fm_filt_<j>``: learned filtration j on the 112 µm tiles, colours over the 2nd-98th percentile of that filtration on
  all slides of the same fold model (filtrations of different fold models are not matched);
- ``fm_pers_<j>``: persistence of the class born at the tile (death - birth), 0 to the 99th percentile;
- for comparison, copied from out/togl/viewer: ``si_share`` (fixed stromal + immune share, 100 µm grid) and the
  filtrations learned on cell-type composition (``filt_<j>``), each on its own grid (meta.layers).
Labels carry each FM filtration's Spearman ρ with the stromal + immune share of the 100 µm bin under the tile centre.

Also writes out/togl_fm/filtration_celltypes.csv: per slide and FM filtration, the Spearman ρ of the filtration with
each cell-type share and log density (the composition graph node features, matched by tile centre), and
out/togl_fm/filtration_celltypes_summary.csv (per fold model and filtration: median ρ over slides per feature).
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import h5py
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from scipy import stats

import scar_fields as sf
import togl_graphs as tg
import vlm_fields as vf
from run_scar_fields import LIVER, render

HERE = Path(__file__).resolve().parent
SYM = os.environ.get("TOGL_SYM", "0") == "1"  # render the symmetrised-edge runs (togl_config.py)
FM_G, COMP_G = HERE / "out" / "togl_fm", HERE / "out" / "togl"  # graphs and the base composition viewer
FM = HERE / "out" / ("togl_fm_sym" if SYM else "togl_fm")
COMP = HERE / "out" / ("togl_sym" if SYM else "togl")
OUT = FM / "viewer"


def tile_raster(z, values: np.ndarray, sub: int = 2):
    origin = {int(r[0]): (r[1], r[2]) for r in z["origin"]}
    ps = []
    for tid, (x0, y0) in origin.items():
        m = z["tissue"] == tid
        ij = z["ij"][m]
        f = np.full(ij.max(0) + 1, np.nan)
        f[ij[:, 0], ij[:, 1]] = values[m]
        ps.append(vf.Piece(tid, (x0, y0), f))
    return vf.display_raster(ps, sub=sub)


def comp_at_tiles(z, comp_meta: dict, g) -> np.ndarray:
    """Composition-graph node features at each tile centre (NaN where the centre falls outside that tissue mask)."""
    origin = {int(r[0]): (r[1], r[2]) for r in z["origin"]}
    o = np.array([origin[int(t)] for t in z["tissue"]])
    cx = o[:, 0] + (z["ij"][:, 1] + 0.5) * vf.TILE_PX
    cy = o[:, 1] + (z["ij"][:, 0] + 0.5) * vf.TILE_PX
    (ox, oy), b = comp_meta["origin_px"], comp_meta["bin_px"]
    r, c = np.floor((cy - oy) / b).astype(int), np.floor((cx - ox) / b).astype(int)
    H, W = comp_meta["shape"]
    index = -np.ones((H, W), dtype=np.int64)
    index[g["rc"][:, 0], g["rc"][:, 1]] = np.arange(len(g["rc"]))
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    n = np.full(len(cx), -1)
    n[ok] = index[r[ok], c[ok]]
    out = np.full((len(cx), g["x"].shape[1]), np.nan)
    out[n >= 0] = g["x"][n[n >= 0]]
    return out


def fold_ranges(exp: dict) -> dict:
    folds = {s: int(z["fold"]) for s, z in exp.items()}
    ranges = {}
    for fold in set(folds.values()):
        members = [s for s, f in folds.items() if f == fold]
        F = np.concatenate([exp[s]["F"] for s in members])
        P = np.concatenate([exp[s]["pers"] for s in members])
        ranges[fold] = {"F": np.percentile(F, [2, 98], axis=0), "P": np.percentile(P, 99, axis=0)}
        if "attr" in exp[members[0]]:
            A = np.concatenate([exp[s]["attr"] for s in members])
            ranges[fold]["A"] = np.percentile(np.abs(A[A != 0]).reshape(-1), 99) if (A != 0).any() else 1e-9
        if "h1_pers" in exp[members[0]]:  # enclosed regions (H1 bars), nonzero entries only
            H = np.concatenate([exp[s]["h1_pers"] for s in members])
            HA = np.concatenate([exp[s]["h1_attr"] for s in members])
            ranges[fold]["H1"] = float(np.percentile(H[H > 0], 99)) if (H > 0).any() else 1e-9
            ranges[fold]["H1A"] = float(np.percentile(np.abs(HA[H > 0]), 99)) if (H > 0).any() else 1e-9
    return ranges


def load(folder: Path) -> dict:
    return {f.stem: np.load(f) for f in sorted(folder.glob("*.npz"))} if folder.exists() else {}


def main() -> None:
    exp = load(FM / "filtrations")
    folds = {s: int(z["fold"]) for s, z in exp.items()}
    k = next(iter(exp.values()))["F"].shape[1]
    ranges = fold_ranges(exp)
    # strongly domain-regularised TOGL (togl_model.py), on Virchow2 tiles and on the composition grid
    reg = {(v, tag): load(base / f"filtrations_togl_reg{tag}") for v, base in (("fm", FM), ("comp", COMP))
           for tag in ("strong", "v2")}
    if SYM:  # the symmetrised composition TOGL replaces the copied (one-directional) composition filtrations
        reg[("comp", "plain")] = load(COMP / "filtrations")
        for v, base in (("fm", FM), ("comp", COMP)):  # slide-level diagram readout (gfl_model.py)
            reg[(v, "gfl")] = load(base / "filtrations_gfl")
            reg[(v, "gfl_h01")] = load(base / "filtrations_gfl_h01")  # with H1 (enclosed regions)
    reg ={key: e for key, e in reg.items() if e}
    reg_ranges = {v: fold_ranges(e) for v, e in reg.items() if e}
    with h5py.File(LIVER / "gtex_liver_cells.h5ad", "r") as h:
        types = [t.decode() if isinstance(t, bytes) else t for t in h["obs/cell_type/categories"][:]]
    feats = types + ["log_density"]
    si_cols = [i for i, t in enumerate(types) if t in sf.STROMAL + sf.IMMUNE]
    stage = tg.slides().set_index("slide")["stage"]
    listing, corr = [], []
    for slide, e in exp.items():
        z = np.load(FM_G / "graphs" / f"{slide}.npz")
        g = np.load(COMP_G / "graphs" / f"{slide}.npz")
        cmeta = json.loads((COMP_G / "viewer" / slide / "fields.json").read_text())
        comp = comp_at_tiles(z, cmeta, g)
        si = comp[:, si_cols].sum(1)
        ok = np.isfinite(si)
        fold = folds[slide]
        folder = OUT / slide
        folder.mkdir(parents=True, exist_ok=True)
        cplace = {"origin_px": cmeta["origin_px"], "bin_px": cmeta["bin_px"], "shape": cmeta["shape"]}
        fields, layers = [], {}
        for j in range(k):
            lo, hi = ranges[fold]["F"][:, j]
            rho = stats.spearmanr(e["F"][ok, j], si[ok])[0] if ok.sum() > 10 else np.nan
            for fi, name in enumerate(feats):
                v = np.isfinite(comp[:, fi])
                corr.append({"slide": slide, "fold": fold, "filtration": j + 1, "feature": name,
                             "rho": stats.spearmanr(e["F"][v, j], comp[v, fi])[0] if v.sum() > 10 else np.nan})
            raster, origin, bin_px = tile_raster(z, e["F"][:, j])
            mpimg.imsave(folder / f"fm_filt_{j}.png", render(raster, lo, hi, "viridis"))
            fields.append({"name": f"fm_filt_{j}", "label": f"Virchow2 TOGL filtration {j + 1} (fold {fold} model; ρ "
                           f"with stromal + immune {rho:+.2f})", "lo": float(lo), "hi": float(hi), "cmap": "viridis"})
            layers[f"fm_filt_{j}"] = {"origin_px": origin, "bin_px": bin_px, "shape": raster.shape}
        for j in range(k):
            hi = float(max(ranges[fold]["P"][j], 1e-9))
            raster, origin, bin_px = tile_raster(z, e["pers"][:, j])
            mpimg.imsave(folder / f"fm_pers_{j}.png", render(raster, 0.0, hi, "magma"))
            fields.append({"name": f"fm_pers_{j}", "label": f"Virchow2 TOGL: persistence of the class born here, "
                           f"filtration {j + 1}", "lo": 0.0, "hi": hi, "cmap": "magma"})
            layers[f"fm_pers_{j}"] = {"origin_px": origin, "bin_px": bin_px, "shape": raster.shape}
        for (v, tag), e_reg in reg.items():
            if slide not in e_reg:
                continue
            er, rf = e_reg[slide], int(e_reg[slide]["fold"])
            regname = {"strong": "domain regularisation v1", "v2": "domain regularisation v2 (IQR, area)",
                       "plain": "no regularisation", "gfl": "GFL diagram readout",
                       "gfl_h01": "GFL readout with H1"}[tag]
            what = "Virchow2" if v == "fm" else "Composition"
            kinds = [("filt", er["F"]), ("pers", er["pers"])] + ([("attr", np.where(er["attr"] == 0, np.nan, er["attr"]))] if "attr" in er else [])
            if "h1_pers" in er:
                off = er["h1_pers"] == 0
                kinds += [("h1", np.where(off, np.nan, er["h1_pers"])), ("h1attr", np.where(off, np.nan, er["h1_attr"]))]
            for kind, arr in kinds:
                for j in range(k):
                    if kind == "filt":
                        lo, hi = reg_ranges[(v, tag)][rf]["F"][:, j]
                        cmap, lab = "viridis", f"{what} {'GFL' if tag.startswith('gfl') else 'TOGL'} + {regname}: filtration {j + 1} (fold {rf})"
                    elif kind == "h1":
                        lo, hi = 0.0, float(reg_ranges[(v, tag)][rf]["H1"])
                        cmap, lab = "magma", f"{what} {regname}: enclosed regions (H1), persistence of the largest enclosing bar, filtration {j + 1}"
                    elif kind == "h1attr":
                        hi = float(reg_ranges[(v, tag)][rf]["H1A"])
                        lo, cmap = -hi, "RdBu_r"
                        lab = f"{what} {regname}: enclosed region's contribution to predicted stage (red raises), filtration {j + 1}"
                    elif kind == "pers":
                        lo, hi = 0.0, float(max(reg_ranges[(v, tag)][rf]["P"][j], 1e-9))
                        cmap, lab = "magma", f"{what} TOGL + {regname}: persistence, filtration {j + 1}"
                    else:  # signed contribution of the bar born at the node to the predicted stage
                        hi = float(reg_ranges[(v, tag)][rf]["A"])
                        lo, cmap = -hi, "RdBu_r"
                        lab = f"{what} {regname}: bar contribution to predicted stage (red raises), filtration {j + 1}"
                    if v == "fm":
                        raster, origin, bin_px = tile_raster(z, arr[:, j])
                        place = {"origin_px": origin, "bin_px": bin_px, "shape": raster.shape}
                    else:
                        raster = np.full(cmeta["shape"], np.nan)
                        raster[g["rc"][:, 0], g["rc"][:, 1]] = arr[:, j]
                        place = cplace
                    name = {"strong": f"{v}_reg_{kind}_{j}", "v2": f"{v}_regv2_{kind}_{j}",
                            "plain": f"{v}_{kind}_{j}", "gfl": f"{v}_gfl_{kind}_{j}",
                            "gfl_h01": f"{v}_gflh1_{kind}_{j}"}[tag]
                    mpimg.imsave(folder / f"{name}.png", render(raster, lo, hi, cmap))
                    fields.append({"name": name, "label": lab, "lo": float(lo), "hi": float(hi), "cmap": cmap})
                    layers[name] = place
        for f in cmeta["fields"]:
            if f["name"] == "si_share" or (f["name"].startswith("filt_") and not SYM):
                shutil.copyfile(COMP_G / "viewer" / slide / f"{f['name']}.png", folder / f"{f['name']}.png")
                lab = f["label"].replace("Learned filtration", "Composition TOGL filtration")
                fields.append({**f, "label": lab})
                layers[f["name"]] = cplace
        first = layers[fields[0]["name"]]
        meta = {"slide": slide, **first, "params": {"bin_um": round(vf.TILE_PX * sf.UM_PER_PX, 1), "sigma_um": 0,
                                                     "k": 0}, "fields": fields, "layers": layers}
        (folder / "fields.json").write_text(json.dumps(meta, indent=1, default=float))
        listing.append({"slide": slide, "stage": int(stage[slide]),
                        "group": f"stage {int(stage[slide])} · fold {fold} · predicted {float(e['pred']):.1f}"})
    lst = pd.DataFrame(listing).sort_values(["stage", "slide"], ascending=[False, True])
    lst[["slide", "group"]].to_csv(FM / "viewer_slides.csv", index=False)
    c = pd.DataFrame(corr)
    c.to_csv(FM / "filtration_celltypes.csv", index=False)
    summ = c.groupby(["fold", "filtration", "feature"])["rho"].median().unstack("feature")
    summ.to_csv(FM / "filtration_celltypes_summary.csv")
    print(summ.round(2).to_string())
    print(len(lst), "slides rendered")


if __name__ == "__main__":
    main()
