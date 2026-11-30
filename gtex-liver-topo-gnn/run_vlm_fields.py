"""Render the Phase 1b candidate fields (vlm_fields.py) on the 12 development slides for the viewer, plus the Phase 1
field (stromal + immune fraction, sigma 100 µm) for comparison. Writes out/vlm_fields/<slide>/ (fields.json, PNGs)
and out/vlm_fields/sanity.csv: per slide and candidate, the mean tile score and its Spearman correlation with the
tile's stromal + immune share of HistoPLUS cells. Development slides only.
"""
import json
from pathlib import Path

import h5py
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from scipy import stats

import phase1_config as cfg
import scar_fields as sf
import vlm_fields as vf
from run_scar_fields import LIVER, read_cells, render

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "vlm_fields"


def main() -> None:
    dev = pd.read_csv(HERE / "dev_set.csv")
    rows = pd.read_csv(LIVER / "slides.csv").set_index("Tissue Sample ID")
    rasters, sanity = {}, []
    with h5py.File(LIVER / "gtex_liver_cells.h5ad", "r") as f:
        types = [t.decode() if isinstance(t, bytes) else t for t in f["obs/cell_type/categories"][:]]
        si_type = np.isin(np.array(types), sf.STROMAL + sf.IMMUNE)
        for slide, group in zip(dev["slide"], dev["group"]):
            xy, codes = read_cells(slide, rows, f)
            xy = np.asarray(xy, dtype=np.float64)
            tiles = vf.tile_table(slide)
            # stromal + immune share of the cells in each tile (tiles hold ~99% of cells)
            share = {}
            for tissue_id, t in tiles.groupby("tissue_id"):
                x0, y0 = t["minx"].min(), t["miny"].min()
                key = {(int(round((a - x0) / vf.TILE_PX)), int(round((b - y0) / vf.TILE_PX))): int(i)
                       for i, a, b in zip(t["tile_id"], t["minx"], t["miny"])}
                ix = np.floor((xy[:, 0] - x0) / vf.TILE_PX).astype(int)
                iy = np.floor((xy[:, 1] - y0) / vf.TILE_PX).astype(int)
                hit = [key.get((a, b)) for a, b in zip(ix, iy)]
                df = pd.DataFrame({"tile": hit, "si": si_type[codes]}).dropna()
                g = df.groupby("tile")["si"].agg(["mean", "size"])
                share.update({int(k): v for k, v in g.loc[g["size"] >= 5, "mean"].items()})
            out = {}
            for name, cand in vf.CANDIDATES.items():
                scores = vf.tile_scores(slide, cand)
                out[name] = vf.display_raster(vf.pieces(tiles, scores))
                common = [k for k in share if k in scores]
                rho = stats.spearmanr([scores[k] for k in common], [share[k] for k in common])[0]
                sanity.append({"slide": slide, "group": group, "candidate": name,
                               "mean_score": float(np.mean(list(scores.values()))), "spearman_vs_si_share": rho})
            fields = sf.compute(xy, types, codes, sigma_um=cfg.SIGMA_UM)
            g = fields["grid"]
            out["phase1_stromal_immune_frac"] = (fields["fields"]["stromal_immune_frac"], g.origin_px, g.bin_px)
            rasters[(slide, group)] = out
            print(slide, flush=True)
    names = list(vf.CANDIDATES) + ["phase1_stromal_immune_frac"]
    labels = {**{k: c.label for k, c in vf.CANDIDATES.items()},
              "phase1_stromal_immune_frac": "Phase 1 field: stromal + immune fraction (cells)"}
    ranges = {n: tuple(float(v) for v in np.nanpercentile(
        np.concatenate([r[n][0].ravel() for r in rasters.values()]), [2, 98])) for n in names}
    for (slide, group), out in rasters.items():
        folder = OUT / slide
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"slide": slide, "group": group, "params": {"bin_um": round(vf.TILE_PX * sf.UM_PER_PX, 1),
                "sigma_um": 0, "k": 0}, "fields": [], "layers": {}}
        for n in names:
            raster, origin, bin_px = out[n]
            lo, hi = ranges[n]
            mpimg.imsave(folder / f"{n}.png", render(raster, lo, hi, "magma"))
            meta["fields"].append({"name": n, "label": labels[n], "lo": lo, "hi": hi, "cmap": "magma"})
            meta["layers"][n] = {"origin_px": origin, "bin_px": bin_px, "shape": raster.shape}
        first = meta["layers"][names[0]]
        meta.update(origin_px=first["origin_px"], bin_px=first["bin_px"], shape=first["shape"])
        (folder / "fields.json").write_text(json.dumps(meta, indent=1))
    s = pd.DataFrame(sanity)
    s.to_csv(OUT / "sanity.csv", index=False)
    print(s.groupby(["candidate", "group"])[["mean_score", "spearman_vs_si_share"]].median().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
