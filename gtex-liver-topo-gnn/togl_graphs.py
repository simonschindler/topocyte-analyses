"""Grid graphs for the minimal TOGL benchmark: one node per 100 µm bin of tissue, 4-neighbour edges (planar).

Node features (15): the smoothed share of each of the 14 HistoPLUS types (Gaussian sigma 100 µm on bin counts) and
log(1 + smoothed cells per mm²). The tissue mask is scar_fields.tissue_mask on this grid. Slides: the ordinal series
(phase1_ordinal.csv, include), dev set excluded. Writes out/togl/graphs/<slide>.npz (x, edge_index, rc, y).

  togl_graphs.py TASK NTASK
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

import scar_fields as sf
from phase1_run import chunk, cohort
from run_scar_fields import read_cells

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "togl" / "graphs"
BIN_UM = 100.0
SIGMA_UM = 100.0


def slides() -> pd.DataFrame:
    o = pd.read_csv(HERE / "phase1_ordinal.csv")
    dev = set(pd.read_csv(HERE / "dev_set.csv")["slide"])
    return o[o["include"] & ~o["slide"].isin(dev)][["slide", "stage"]].sort_values("slide").reset_index(drop=True)


def grid_graph(xy: np.ndarray, codes: np.ndarray, n_types: int):
    bin_px = BIN_UM / sf.UM_PER_PX
    sigma = SIGMA_UM / BIN_UM
    grid = sf.make_grid(xy, bin_px, pad_bins=int(np.ceil(3 * sigma)) + 1)
    iy, ix = grid.index(xy)
    counts = np.zeros((n_types, *grid.shape))
    np.add.at(counts, (codes, iy, ix), 1.0)
    sm = np.stack([ndimage.gaussian_filter(c, sigma, mode="constant", truncate=3.0) for c in counts])
    total = sm.sum(0)
    raw = counts.sum(0)
    bin_mm2 = (BIN_UM / 1000) ** 2
    mask = sf.tissue_mask(total * 4 * np.pi * sigma**2, raw, bin_mm2)
    rows, cols = np.nonzero(mask)
    index = -np.ones(grid.shape, dtype=np.int64)
    index[rows, cols] = np.arange(len(rows))
    shares = (sm[:, rows, cols] / np.maximum(total[rows, cols], 1e-12)).T
    density = np.log1p(total[rows, cols] / bin_mm2)[:, None]
    x = np.hstack([shares, density]).astype(np.float32)
    edges = []
    for dr, dc in ((0, 1), (1, 0)):
        a = index[: grid.shape[0] - dr, : grid.shape[1] - dc]
        b = index[dr:, dc:]
        ok = (a >= 0) & (b >= 0)
        edges.append(np.stack([a[ok], b[ok]]))
    return x, np.concatenate(edges, axis=1), np.stack([rows, cols], 1)


def main(task: int, ntask: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, f, types = cohort()
    s = slides()
    for slide, stage in chunk(list(zip(s["slide"], s["stage"])), task, ntask):
        xy, codes = read_cells(slide, rows, f)
        x, ei, rc = grid_graph(np.asarray(xy, float), np.asarray(codes), len(types))
        np.savez_compressed(OUT / f"{slide}.npz", x=x, edge_index=ei, rc=rc, y=np.float32(stage))
        print(slide, x.shape[0], ei.shape[1], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
