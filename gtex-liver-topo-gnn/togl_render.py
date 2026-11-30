"""Viewer layers of the learned TOGL filtrations (prompt 6, Phase 2), from the repeat-0 fold models (togl_train.py
export): each slide shows the filtrations of the model that held it out.

Per slide, on its 100 µm grid (togl_graphs.py), as fields.json + PNGs under out/togl/viewer/<slide>/:
- ``si_share``: the fixed stromal + immune share of the node (the Phase 1 field at 100 µm), for comparison;
- ``filt_<j>``: learned filtration j; colours span the 2nd-98th percentile of that filtration over all slides of the
  same fold model (filtrations of different fold models are separate functions and are not matched);
- ``pers_<j>``: persistence of the class born at the node (death - birth) under filtration j, 0 to the 99th percentile.
Labels carry each filtration's Spearman correlation with ``si_share`` on that slide. Also writes out/togl/viewer_slides.csv
(stage 4 first) for serve.py --slides.
"""
import json
from pathlib import Path

import h5py
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from scipy import stats

import scar_fields as sf
import togl_graphs as tg
from run_scar_fields import LIVER, read_cells, render

HERE = Path(__file__).resolve().parent
TOGL = HERE / "out" / "togl"
OUT = TOGL / "viewer"


def main() -> None:
    files = sorted((TOGL / "filtrations").glob("*.npz"))
    exp = {f.stem: np.load(f) for f in files}
    folds = {s: int(z["fold"]) for s, z in exp.items()}
    k = next(iter(exp.values()))["F"].shape[1]
    ranges = {}
    for fold in set(folds.values()):
        members = [s for s, f in folds.items() if f == fold]
        F = np.concatenate([exp[s]["F"] for s in members])
        P = np.concatenate([exp[s]["pers"] for s in members])
        ranges[fold] = {"F": np.percentile(F, [2, 98], axis=0), "P": np.percentile(P, 99, axis=0)}
    rows = pd.read_csv(LIVER / "slides.csv").set_index("Tissue Sample ID")
    stage = tg.slides().set_index("slide")["stage"]
    listing = []
    with h5py.File(LIVER / "gtex_liver_cells.h5ad", "r") as h:
        types = [t.decode() if isinstance(t, bytes) else t for t in h["obs/cell_type/categories"][:]]
        si_cols = [i for i, t in enumerate(types) if t in sf.STROMAL + sf.IMMUNE]
        for slide, z in exp.items():
            xy, _ = read_cells(slide, rows, h)
            bin_px = tg.BIN_UM / sf.UM_PER_PX
            grid = sf.make_grid(np.asarray(xy, float), bin_px, pad_bins=int(np.ceil(3 * tg.SIGMA_UM / tg.BIN_UM)) + 1)
            g = np.load(TOGL / "graphs" / f"{slide}.npz")
            rc = g["rc"]
            si = g["x"][:, si_cols].sum(1)
            fold = folds[slide]
            folder = OUT / slide
            folder.mkdir(parents=True, exist_ok=True)

            def raster(v):
                a = np.full(grid.shape, np.nan)
                a[rc[:, 0], rc[:, 1]] = v
                return a

            fields = [{"name": "si_share", "label": "Fixed: stromal + immune share (Phase 1 field, 100 µm)",
                       "lo": 0.0, "hi": 0.8, "cmap": "magma"}]
            mpimg.imsave(folder / "si_share.png", render(raster(si), 0.0, 0.8, "magma"))
            for j in range(k):
                lo, hi = ranges[fold]["F"][:, j]
                rho = stats.spearmanr(z["F"][:, j], si)[0]
                mpimg.imsave(folder / f"filt_{j}.png", render(raster(z["F"][:, j]), lo, hi, "viridis"))
                fields.append({"name": f"filt_{j}", "label": f"Learned filtration {j + 1} (fold {fold} model; ρ with "
                               f"stromal + immune {rho:+.2f})", "lo": float(lo), "hi": float(hi), "cmap": "viridis"})
            for j in range(k):
                hi = float(max(ranges[fold]["P"][j], 1e-9))
                mpimg.imsave(folder / f"pers_{j}.png", render(raster(z["pers"][:, j]), 0.0, hi, "magma"))
                fields.append({"name": f"pers_{j}", "label": f"Persistence of the class born here, filtration {j + 1}",
                               "lo": 0.0, "hi": hi, "cmap": "magma"})
            meta = {"slide": slide, "origin_px": grid.origin_px, "bin_px": grid.bin_px, "shape": grid.shape,
                    "params": {"bin_um": tg.BIN_UM, "sigma_um": tg.SIGMA_UM, "k": 0}, "fields": fields}
            (folder / "fields.json").write_text(json.dumps(meta, indent=1))
            listing.append({"slide": slide, "stage": int(stage[slide]),
                            "group": f"stage {int(stage[slide])} · fold {fold} · predicted {float(z['pred']):.1f}"})
    lst = pd.DataFrame(listing).sort_values(["stage", "slide"], ascending=[False, True])
    lst[["slide", "group"]].to_csv(TOGL / "viewer_slides.csv", index=False)
    print(len(lst), "slides rendered")


if __name__ == "__main__":
    main()
