"""Compute the candidate scar fields (scar_fields.py) of the development-set slides and render them for the viewer.

Writes out/scar_fields/<slide>/fields.npz, one <field>.png per field (one pixel per grid bin, transparent outside the
tissue mask) and fields.json (grid placement in level-0 px, colour range per field), plus out/scar_fields/summary.csv.
Each field's colour range is shared by all development slides, so the slides compare by colour.
"""
import json
import sys
import time
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd

import scar_fields as sf

HERE = Path(__file__).resolve().parent
LIVER = Path("/nobackup/lab_rendeiro/projects/topocyte/topocyte_data/gtex_tissues/liver")
OUT = HERE / "out" / "scar_fields"
DIVERGING = {"si_coloc_excess", "immune_around_stromal", "both_enriched"}


def read_cells(slide: str, rows: pd.DataFrame, f: h5py.File) -> tuple[np.ndarray, np.ndarray]:
    r = rows.loc[slide]
    s, e = int(r["row_start"]), int(r["row_end"])
    return f["obsm/spatial"][s:e], f["obs/cell_type/codes"][s:e].astype(np.int64)


def colour_range(name: str, values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(values, [2, 98])
    if name in DIVERGING:
        m = max(abs(lo), abs(hi))
        return -float(m), float(m)
    return float(lo), float(hi)


def render(field: np.ndarray, lo: float, hi: float, cmap: str) -> np.ndarray:
    rgba = matplotlib.colormaps[cmap](np.clip((field - lo) / (hi - lo), 0, 1))
    rgba[..., 3] = np.isfinite(field)
    return (rgba * 255).round().astype(np.uint8)


def main() -> None:
    t0 = time.time()
    dev = pd.read_csv(HERE / "dev_set.csv")
    slides = dev["slide"].tolist()
    rows = pd.read_csv(LIVER / "slides.csv").set_index("Tissue Sample ID")
    results = {}
    with h5py.File(LIVER / "gtex_liver_cells.h5ad", "r") as f:
        types = [t.decode() if isinstance(t, bytes) else t for t in f["obs/cell_type/categories"][:]]
        for slide in slides:
            xy, codes = read_cells(slide, rows, f)
            results[slide] = sf.compute(xy, types, codes)
            print(f"{slide}: {len(xy):,} cells, {results[slide]['tissue_mm2']:.1f} mm², "
                  f"{results[slide]['n_pieces']} pieces, {time.time() - t0:.0f}s", flush=True)
    ranges = {name: colour_range(name, np.concatenate([r["fields"][name].ravel() for r in results.values()]))
              for name in sf.FIELDS}
    import matplotlib.image as mpimg
    summary = []
    for slide, r in results.items():
        folder = OUT / slide
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "fields.npz", mask=r["mask"], **r["fields"])
        meta = {"slide": slide, "group": dev.set_index("slide").loc[slide, "group"],
                "origin_px": r["grid"].origin_px, "bin_px": r["grid"].bin_px, "shape": r["grid"].shape,
                "params": r["params"], "fields": []}
        for name in sf.FIELDS:
            lo, hi = ranges[name]
            cmap = "RdBu_r" if name in DIVERGING else ("viridis" if name == "density" else "magma")
            mpimg.imsave(folder / f"{name}.png", render(r["fields"][name], lo, hi, cmap))
            meta["fields"].append({"name": name, "label": sf.LABELS[name], "lo": lo, "hi": hi, "cmap": cmap})
        (folder / "fields.json").write_text(json.dumps(meta, indent=1))
        row = {"slide": slide, "group": meta["group"], "tissue_mm2": r["tissue_mm2"], "n_pieces": r["n_pieces"],
               **{f"share_{k}": v for k, v in r["shares"].items()}}
        for name in sf.FIELDS:
            v = r["fields"][name]
            row[f"{name}_mean"], row[f"{name}_p95"] = float(np.nanmean(v)), float(np.nanpercentile(v, 95))
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    (OUT / "ranges.json").write_text(json.dumps(ranges, indent=1))
    print(f"done in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
