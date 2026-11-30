"""One smoothing bandwidth of the sigma sweep on the 12 development slides (grid only): run_sigma_sweep.py SIGMA_UM.

Writes out/sigma_sweep/sigma_<s>/: <slide>.csv (H1 classes of the stromal + immune fraction's superlevel sets),
summary.csv (one row per slide) and contact_sheet.png (field and the 15 most persistent classes' death points).
"""
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import persistence_compare as pc
import scar_fields as sf
from run_scar_fields import LIVER, read_cells

HERE = Path(__file__).resolve().parent
TAUS = (0.05, 0.1, 0.15, 0.2, 0.3)
TOP = 15


def main(sigma_um: float) -> None:
    out = HERE / "out" / "sigma_sweep" / f"sigma_{sigma_um:g}"
    out.mkdir(parents=True, exist_ok=True)
    dev = pd.read_csv(HERE / "dev_set.csv")
    rows = pd.read_csv(LIVER / "slides.csv").set_index("Tissue Sample ID")
    summary, sheet = [], []
    with h5py.File(LIVER / "gtex_liver_cells.h5ad", "r") as f:
        types = [t.decode() if isinstance(t, bytes) else t for t in f["obs/cell_type/categories"][:]]
        for slide, group in zip(dev["slide"], dev["group"]):
            xy, codes = read_cells(slide, rows, f)
            fields = sf.compute(np.asarray(xy, dtype=np.float64), types, codes, sigma_um=sigma_um)
            h1 = pc.grid_h1(fields["fields"]["stromal_immune_frac"], fields["grid"])
            h1.to_csv(out / f"{slide}.csv", index=False)
            area = fields["tissue_mm2"]
            finite = h1[~h1["capped"]]
            row = {"slide": slide, "group": group, "sigma_um": sigma_um, "tissue_mm2": area, "n_classes": len(h1),
                   **pc.summarise(h1, area, thresholds=TAUS)}
            for t in TAUS:
                row[f"total_pers_ge_{t}_per_mm2"] = finite.loc[finite["persistence"] >= t, "persistence"].sum() / area
            summary.append(row)
            sheet.append((slide, group, fields, h1))
            print(f"sigma {sigma_um:g}: {slide} {group} total {row['total_pers_per_mm2']:.3f}", flush=True)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    for (slide, group, fields, h1), ax in zip(sheet, axes.ravel()):
        g = fields["grid"]
        r, c = g.shape
        extent = [g.origin_px[0], g.origin_px[0] + c * g.bin_px, g.origin_px[1] + r * g.bin_px, g.origin_px[1]]
        ax.imshow(fields["fields"]["stromal_immune_frac"], cmap="magma", vmin=0, vmax=0.8, extent=extent,
                  interpolation="nearest")
        top = h1[~h1["capped"]].nlargest(TOP, "persistence")
        ax.scatter(top["x_px"], top["y_px"], s=12 + 300 * top["persistence"], facecolors="none", edgecolors="cyan")
        ax.set_title(f"{group} {slide}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"stromal + immune fraction, σ = {sigma_um:g} µm, top {TOP} finite H1 classes by persistence")
    fig.tight_layout()
    fig.savefig(out / "contact_sheet.png", dpi=60)


if __name__ == "__main__":
    main(float(sys.argv[1]))
