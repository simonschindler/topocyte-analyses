"""Grid versus cells: H1 of the stromal + immune fraction's superlevel sets on the 12 development slides.

Writes out/persistence_compare/<slide>_<method>.csv (one row per H1 class), summary.csv (one row per slide and
method) and contact_sheet.png (per slide: grid field and cell values, the 15 most persistent classes' death points).
"""
import sys
import time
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
OUT = HERE / "out" / "persistence_compare"
K = 15
RADII_UM = (50.0, 100.0)
TOP = 15


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = pd.read_csv(HERE / "dev_set.csv")
    rows = pd.read_csv(LIVER / "slides.csv").set_index("Tissue Sample ID")
    summary, sheet = [], []
    with h5py.File(LIVER / "gtex_liver_cells.h5ad", "r") as f:
        types = [t.decode() if isinstance(t, bytes) else t for t in f["obs/cell_type/categories"][:]]
        si_type = np.isin(np.array(types), sf.STROMAL + sf.IMMUNE)
        for slide, group in zip(dev["slide"], dev["group"]):
            xy, codes = read_cells(slide, rows, f)
            xy = np.asarray(xy, dtype=np.float64)
            fields = sf.compute(xy, types, codes)
            area = fields["tissue_mm2"]
            results = {"grid": pc.grid_h1(fields["fields"]["stromal_immune_frac"], fields["grid"])}
            essentials = {"grid": 0}
            value = pc.cell_values(xy, si_type[codes], K)
            for r in RADII_UM:
                results[f"cells_r{r:.0f}"], essentials[f"cells_r{r:.0f}"] = pc.cell_h1(xy, value, sf.UM_PER_PX, r)
            for method, h1 in results.items():
                h1.to_csv(OUT / f"{slide}_{method}.csv", index=False)
                summary.append({"slide": slide, "group": group, "method": method, "tissue_mm2": area,
                                "n_classes": len(h1), "n_essential": essentials[method], **pc.summarise(h1, area)})
            sheet.append((slide, group, fields, xy, value, results))
            print(f"{slide} {group}: {len(xy):,} cells, " + ", ".join(
                f"{m} {pc.summarise(h, area)['total_pers_per_mm2']:.2f}" for m, h in results.items())
                + f", {time.time() - t0:.0f}s", flush=True)
    table = pd.DataFrame(summary)
    table.to_csv(OUT / "summary.csv", index=False)
    wide = table.pivot(index=["slide", "group"], columns="method", values="total_pers_per_mm2")
    print(wide.round(3).to_string())
    print("Spearman across slides:\n", wide.corr(method="spearman").round(2).to_string())
    for col in ("total_pers_per_mm2", "n_per_mm2_pers_ge_0.1", "n_per_mm2_pers_ge_0.2", "n_essential"):
        print(col, "\n", table.groupby(["method", "group"])[col].median().unstack().round(3).to_string())

    fig, axes = plt.subplots(len(sheet), 2, figsize=(12, 5.5 * len(sheet)))
    for (slide, group, fields, xy, value, results), (a, b) in zip(sheet, axes):
        g = fields["grid"]
        rows_, cols_ = g.shape
        extent = [g.origin_px[0], g.origin_px[0] + cols_ * g.bin_px, g.origin_px[1] + rows_ * g.bin_px, g.origin_px[1]]
        a.imshow(fields["fields"]["stromal_immune_frac"], cmap="magma", vmin=0, vmax=0.8, extent=extent,
                 interpolation="nearest")
        top = results["grid"].nlargest(TOP, "persistence")
        a.scatter(top["x_px"], top["y_px"], s=12 + 300 * top["persistence"], facecolors="none", edgecolors="cyan")
        a.set_title(f"{group} {slide}: grid, top {TOP} H1 deaths", fontsize=9)
        pick = np.random.default_rng(0).choice(len(xy), min(len(xy), 150_000), replace=False)
        b.scatter(xy[pick, 0], xy[pick, 1], c=value[pick], s=0.3, cmap="magma", vmin=0, vmax=0.8, linewidths=0)
        top = results["cells_r50"].nlargest(TOP, "persistence")
        b.scatter(top["x_px"], top["y_px"], s=12 + 300 * top["persistence"], facecolors="none", edgecolors="cyan")
        b.set_xlim(extent[0], extent[1]); b.set_ylim(extent[2], extent[3]); b.set_aspect("equal")
        b.set_title(f"cells (k={K}, Delaunay r≤50 µm), top {TOP} H1 deaths", fontsize=9)
        for ax in (a, b):
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "contact_sheet.png", dpi=60)
    print(f"done in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
