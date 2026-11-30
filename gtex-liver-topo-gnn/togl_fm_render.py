"""Viewer layers and a cell-type summary of the TOGL filtrations learned on Virchow2 tile embeddings (variant "fm").

Per slide, written to out/togl_fm/viewer/<slide>/ (out/togl_fm_sym/viewer with TOGL_SYM=1) as fields.json + value-encoded
PNGs (field_layers.py, "u16rg": the browser colours them), each slide showing the repeat-0 fold model that held it out
(togl_train.py export with TOGL_VARIANT=fm):
- ``fm_filt_<j>``: learned filtration j on the 112 µm tiles;
- ``fm_pers_<j>``: persistence of the class born at the tile (death - birth);
- the regularised / GFL / symmetrised exports present (``<v>_reg_*``, ``<v>_regv2_*``, ``comp_*``, ``<v>_gfl_*``,
  ``<v>_gflh1_*``), including signed bar contributions (``*_attr_*``, ``*_h1attr_*``: diverging, NaN where zero);
- for comparison, copied from out/togl/viewer with their reference sidecars: ``si_share`` (fixed stromal + immune share,
  100 µm grid) and, without TOGL_SYM, the filtrations learned on cell-type composition (``filt_<j>``), each on its own
  grid (meta.layers).
Every learned layer is referenced to the slides held out by the same fold model (``<layer>__fold<f>``, viewer/ref/,
written after all slides from the node values); ``si_share`` to all benchmark slides (``si_share__cohort``).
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
import numpy as np
import pandas as pd
from scipy import stats

import scar_fields as sf
import togl_graphs as tg
import vlm_fields as vf
from run_scar_fields import LIVER
from togl_render import RefSets, fold_key, write_layer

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


def load(folder: Path) -> dict:
    return {f.stem: np.load(f) for f in sorted(folder.glob("*.npz"))} if folder.exists() else {}


def cell_types() -> list[str]:
    with h5py.File(LIVER / "gtex_liver_cells.h5ad", "r") as h:
        return [t.decode() if isinstance(t, bytes) else t for t in h["obs/cell_type/categories"][:]]


def main() -> None:
    exp = load(FM / "filtrations")
    folds = {s: int(z["fold"]) for s, z in exp.items()}
    k = next(iter(exp.values()))["F"].shape[1]
    # strongly domain-regularised TOGL (togl_model.py), on Virchow2 tiles and on the composition grid
    reg = {(v, tag): load(base / f"filtrations_togl_reg{tag}") for v, base in (("fm", FM), ("comp", COMP))
           for tag in ("strong", "v2")}
    if SYM:  # the symmetrised composition TOGL replaces the copied (one-directional) composition filtrations
        reg[("comp", "plain")] = load(COMP / "filtrations")
        for v, base in (("fm", FM), ("comp", COMP)):  # slide-level diagram readout (gfl_model.py)
            reg[(v, "gfl")] = load(base / "filtrations_gfl")
            reg[(v, "gfl_h01")] = load(base / "filtrations_gfl_h01")  # with H1 (enclosed regions)
    reg = {key: e for key, e in reg.items() if e}
    types = cell_types()
    feats = types + ["log_density"]
    si_cols = [i for i, t in enumerate(types) if t in sf.STROMAL + sf.IMMUNE]
    stage = tg.slides().set_index("slide")["stage"]
    listing, corr, refs, copied = [], [], RefSets(), set()
    for slide, e in exp.items():  # pass 1: values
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
            rho = stats.spearmanr(e["F"][ok, j], si[ok])[0] if ok.sum() > 10 else np.nan
            for fi, name in enumerate(feats):
                v = np.isfinite(comp[:, fi])
                corr.append({"slide": slide, "fold": fold, "filtration": j + 1, "feature": name,
                             "rho": stats.spearmanr(e["F"][v, j], comp[v, fi])[0] if v.sum() > 10 else np.nan})
            raster, origin, bin_px = tile_raster(z, e["F"][:, j])
            name = f"fm_filt_{j}"
            fields.append(write_layer(folder, raster, name, f"Virchow2 TOGL filtration {j + 1} (fold {fold} model; ρ "
                                      f"with stromal + immune {rho:+.2f})", "viridis", fold_key(name, fold)))
            refs.add(fold_key(name, fold), slide, e["F"][:, j])
            layers[name] = {"origin_px": origin, "bin_px": bin_px, "shape": raster.shape}
        for j in range(k):
            raster, origin, bin_px = tile_raster(z, e["pers"][:, j])
            name = f"fm_pers_{j}"
            fields.append(write_layer(folder, raster, name, f"Virchow2 TOGL: persistence of the class born here, "
                                      f"filtration {j + 1}", "magma", fold_key(name, fold)))
            refs.add(fold_key(name, fold), slide, e["pers"][:, j])
            layers[name] = {"origin_px": origin, "bin_px": bin_px, "shape": raster.shape}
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
                    diverging = kind in ("attr", "h1attr")
                    if kind == "filt":
                        cmap, lab = "viridis", f"{what} {'GFL' if tag.startswith('gfl') else 'TOGL'} + {regname}: filtration {j + 1} (fold {rf})"
                    elif kind == "h1":
                        cmap, lab = "magma", f"{what} {regname}: enclosed regions (H1), persistence of the largest enclosing bar, filtration {j + 1}"
                    elif kind == "h1attr":
                        cmap = "RdBu_r"
                        lab = f"{what} {regname}: enclosed region's contribution to predicted stage (red raises), filtration {j + 1}"
                    elif kind == "pers":
                        cmap, lab = "magma", f"{what} TOGL + {regname}: persistence, filtration {j + 1}"
                    else:  # signed contribution of the bar born at the node to the predicted stage
                        cmap = "RdBu_r"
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
                    fields.append(write_layer(folder, raster, name, lab, cmap, fold_key(name, rf), diverging))
                    refs.add(fold_key(name, rf), slide, arr[:, j])
                    layers[name] = place
        for f in cmeta["fields"]:
            if f["name"] == "si_share" or (f["name"].startswith("filt_") and not SYM):
                shutil.copyfile(COMP_G / "viewer" / slide / f"{f['name']}.png", folder / f"{f['name']}.png")
                if f.get("encoding") == "u16rg" and f["ref"] not in copied:
                    src = COMP_G / "viewer" / "ref" / f"{f['ref']}.json"
                    if src.is_file():
                        (OUT / "ref").mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(src, OUT / "ref" / src.name)
                        copied.add(f["ref"])
                    else:
                        print("no reference sidecar to copy:", src)
                lab = f["label"].replace("Learned filtration", "Composition TOGL filtration")
                fields.append({**f, "label": lab})
                layers[f["name"]] = cplace
        first = layers[fields[0]["name"]]
        meta = {"slide": slide, **first, "params": {"bin_um": round(vf.TILE_PX * sf.UM_PER_PX, 1), "sigma_um": 0,
                                                     "k": 0}, "fields": fields, "layers": layers}
        (folder / "fields.json").write_text(json.dumps(meta, indent=1, default=float))
        listing.append({"slide": slide, "stage": int(stage[slide]),
                        "group": f"stage {int(stage[slide])} · fold {fold} · export model {float(e['pred']):.1f}"})
    refs.write(OUT)  # pass 2: references, over every slide of each fold model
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
