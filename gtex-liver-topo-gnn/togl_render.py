"""Viewer layers of the learned TOGL filtrations (prompt 6, Phase 2), from the repeat-0 fold models (togl_train.py
export): each slide shows the filtrations of the model that held it out.

Per slide, on its 100 µm grid (togl_graphs.py), as fields.json + value-encoded PNGs (field_layers.py, "u16rg": the
browser colours them) under out/togl/viewer/<slide>/:
- ``si_share``: the fixed stromal + immune share of the node (the Phase 1 field at 100 µm), for comparison; its cohort
  reference is every benchmark slide (``si_share__cohort``);
- ``filt_<j>``: learned filtration j;
- ``pers_<j>``: persistence of the class born at the node (death - birth) under filtration j.
Learned layers are referenced to the slides held out by the same fold model (``<layer>__fold<f>``): filtrations of
different fold models are separate functions and are not matched. References (out/togl/viewer/ref/) are written after
all slides, from the node values. Labels carry each filtration's Spearman correlation with ``si_share`` on that slide.
Also writes out/togl/viewer_slides.csv (stage 4 first) for serve.py --slides.
"""
from __future__ import annotations

import contextlib
import json
import re
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import stats

import field_layers as fl
import scar_fields as sf
import togl_graphs as tg
from run_scar_fields import LIVER, read_cells

HERE = Path(__file__).resolve().parent
TOGL = HERE / "out" / "togl"
OUT = TOGL / "viewer"
COHORT_KEY = "si_share__cohort"


def fold_key(name: str, fold: int) -> str:
    return f"{name}__fold{int(fold)}"


class RefSets:
    """Node values of each reference set (a ref key), gathered over slides; written as field_layers refs."""

    def __init__(self) -> None:
        self.parts = defaultdict(list)
        self.slides = defaultdict(set)

    def add(self, key: str, slide: str, values: np.ndarray) -> None:
        v = np.asarray(values, dtype=np.float32).ravel()
        self.parts[key].append(v[np.isfinite(v)])
        self.slides[key].add(slide)

    def write(self, folder: Path) -> None:
        for key, parts in sorted(self.parts.items()):
            n = len(self.slides[key])
            m = re.search(r"__fold(\d+)$", key)
            label = f"cohort: {n} slides held out by fold model {m.group(1)}" if m else f"cohort: all {n} benchmark slides"
            if not any(p.size for p in parts):
                print("no finite values, no reference:", key)
                continue
            fl.write_ref(folder, key, label, n, parts)


def write_layer(folder: Path, raster: np.ndarray, name: str, label: str, cmap: str, ref: str,
                diverging: bool = False) -> dict:
    """Value-encode one layer to <folder>/<name>.png; its fields.json entry."""
    png, lo, hi = fl.encode(raster)
    (folder / f"{name}.png").write_bytes(png)
    return fl.layer_entry(name, label, cmap, lo, hi, ref, diverging=diverging)


@contextlib.contextmanager
def cohort_cells():
    """(cell types, slide -> its 100 µm grid) from the cohort h5ad."""
    rows = pd.read_csv(LIVER / "slides.csv").set_index("Tissue Sample ID")
    with h5py.File(LIVER / "gtex_liver_cells.h5ad", "r") as h:
        types = [t.decode() if isinstance(t, bytes) else t for t in h["obs/cell_type/categories"][:]]

        def grid_of(slide):
            xy, _ = read_cells(slide, rows, h)
            return sf.make_grid(np.asarray(xy, float), tg.BIN_UM / sf.UM_PER_PX,
                                pad_bins=int(np.ceil(3 * tg.SIGMA_UM / tg.BIN_UM)) + 1)

        yield types, grid_of


def main() -> None:
    files = sorted((TOGL / "filtrations").glob("*.npz"))
    exp = {f.stem: np.load(f) for f in files}
    folds = {s: int(z["fold"]) for s, z in exp.items()}
    k = next(iter(exp.values()))["F"].shape[1]
    stage = tg.slides().set_index("slide")["stage"]
    listing, refs = [], RefSets()
    with cohort_cells() as (types, grid_of):
        si_cols = [i for i, t in enumerate(types) if t in sf.STROMAL + sf.IMMUNE]
        for slide, z in exp.items():  # pass 1: values
            grid = grid_of(slide)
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

            fields = [write_layer(folder, raster(si), "si_share",
                                  "Fixed: stromal + immune share (Phase 1 field, 100 µm)", "magma", COHORT_KEY)]
            refs.add(COHORT_KEY, slide, si)
            for j in range(k):
                rho = stats.spearmanr(z["F"][:, j], si)[0]
                fields.append(write_layer(folder, raster(z["F"][:, j]), f"filt_{j}",
                                          f"Learned filtration {j + 1} (fold {fold} model; ρ with stromal + immune "
                                          f"{rho:+.2f})", "viridis", fold_key(f"filt_{j}", fold)))
                refs.add(fold_key(f"filt_{j}", fold), slide, z["F"][:, j])
            for j in range(k):
                fields.append(write_layer(folder, raster(z["pers"][:, j]), f"pers_{j}",
                                          f"Persistence of the class born here, filtration {j + 1}", "magma",
                                          fold_key(f"pers_{j}", fold)))
                refs.add(fold_key(f"pers_{j}", fold), slide, z["pers"][:, j])
            meta = {"slide": slide, "origin_px": grid.origin_px, "bin_px": grid.bin_px, "shape": grid.shape,
                    "params": {"bin_um": tg.BIN_UM, "sigma_um": tg.SIGMA_UM, "k": 0}, "fields": fields}
            (folder / "fields.json").write_text(json.dumps(meta, indent=1))
            listing.append({"slide": slide, "stage": int(stage[slide]),
                            "group": f"stage {int(stage[slide])} · fold {fold} · export model {float(z['pred']):.1f}"})
    refs.write(OUT)  # pass 2: references, over every slide of each set
    lst = pd.DataFrame(listing).sort_values(["stage", "slide"], ascending=[False, True])
    lst[["slide", "group"]].to_csv(TOGL / "viewer_slides.csv", index=False)
    print(len(lst), "slides rendered")


if __name__ == "__main__":
    main()
