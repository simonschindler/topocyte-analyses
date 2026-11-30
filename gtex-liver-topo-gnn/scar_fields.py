"""Candidate scar-proxy fields on a regular grid, for choosing the Phase 1 field on the development set.

Simon (2026-11-27): the proxy should be a statistical measure, an excess colocalization of the stromal types *and*
immune cells, because scar bands are heavily infiltrated; several candidates go into the viewer and he picks one.

Cells are binned on a square grid (``BIN_UM``), counts are smoothed with a Gaussian (``SIGMA_UM``), and a tissue
mask is taken from the smoothed density. "Counts" below are smoothed counts scaled to cells in the kernel's
effective area (``n_eff``), so the shrinkage pseudo-count ``PRIOR_CELLS`` is in cells.

Groups: S = stromal (Fibroblasts, Muscle Cell, Endothelial Cell, Minor Stromal Cell), I = immune (Lymphocytes,
Neutrophils, Macrophages, Plasmocytes, Eosinophils), the classes of gtex-liver-celltype-slices/common.py.

Fields (NaN outside the mask):
- ``stromal_frac``: S / all, the prompt's original proxy.
- ``stromal_immune_frac``: (S + I) / all.
- ``si_coloc_excess``: of every S∪I cell, the count of S∪I cells among its k nearest others less the hypergeometric
  expectation under the slide's composition (the cell's own label held out), summed locally and divided by k times
  (the local number of S∪I cells + PRIOR_CELLS). The excess share of S∪I neighbours around S∪I cells, beyond the
  slide's composition; 0 where there are no S∪I cells to speak of.
- ``immune_around_stromal``: the same with S as focal cells and I as neighbours: inflamed septa.
- ``both_enriched``: min(log2 enrichment of S, log2 enrichment of I) over the slide's shares, each shrunk toward 1 by
  PRIOR_CELLS: high only where stromal and immune cells are both locally over-represented.
- ``density``: all cells per mm², the negative-control field (not a proxy candidate).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

UM_PER_PX = 0.4942  # GTEx svs level 0
BIN_UM = 50.0
SIGMA_UM = 100.0  # fixed on the dev set (sigma sweep, 2026-11-27)
K = 15
PRIOR_CELLS = 10.0
MASK_REL = 0.25  # mask: smoothed density at least this share of the median over occupied bins
MIN_PIECE_MM2 = 0.25  # smaller mask components are dropped
FILL_HOLE_MM2 = 0.5  # smaller holes (dense scar has few nuclei) in the mask are filled
STROMAL = ("Fibroblasts", "Muscle Cell", "Endothelial Cell", "Minor Stromal Cell")
IMMUNE = ("Lymphocytes", "Neutrophils", "Macrophages", "Plasmocytes", "Eosinophils")
FIELDS = ("stromal_frac", "stromal_immune_frac", "si_coloc_excess", "immune_around_stromal", "both_enriched", "density")
LABELS = {
    "stromal_frac": "Stromal fraction",
    "stromal_immune_frac": "Stromal + immune fraction",
    "si_coloc_excess": "Stromal∪immune colocalization excess",
    "immune_around_stromal": "Immune-around-stromal excess",
    "both_enriched": "Stromal & immune both enriched (log2)",
    "density": "Total cell density (negative control)",
}


@dataclass
class Grid:
    origin_px: tuple[float, float]  # level-0 px of the grid's top-left corner (x, y)
    bin_px: float
    shape: tuple[int, int]  # (rows = y, cols = x)

    def index(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ix = np.floor((xy[:, 0] - self.origin_px[0]) / self.bin_px).astype(np.int64)
        iy = np.floor((xy[:, 1] - self.origin_px[1]) / self.bin_px).astype(np.int64)
        return iy, ix


def make_grid(xy: np.ndarray, bin_px: float, pad_bins: int) -> Grid:
    lo = np.floor(xy.min(axis=0) / bin_px) - pad_bins
    hi = np.floor(xy.max(axis=0) / bin_px) + pad_bins + 1
    return Grid((float(lo[0] * bin_px), float(lo[1] * bin_px)), bin_px, (int(hi[1] - lo[1]), int(hi[0] - lo[0])))


def binned(grid: Grid, iy: np.ndarray, ix: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    out = np.zeros(grid.shape, dtype=np.float64)
    np.add.at(out, (iy, ix), 1.0 if weights is None else weights)
    return out


def hypergeometric_excess(xy: np.ndarray, focal: np.ndarray, target: np.ndarray, k: int) -> np.ndarray:
    """Of each focal cell: target cells among its k nearest others, less k q, q = (n_target - own) / (N - 1)."""
    n = len(xy)
    k = min(k, n - 1)
    out = np.zeros(int(focal.sum()), dtype=np.float64)
    if k <= 0 or not focal.any():
        return out
    where = np.flatnonzero(focal)
    idx = cKDTree(xy).query(xy[where], k=k + 1, workers=4)[1]
    others = idx != where[:, None]
    others[others.all(axis=1), -1] = False  # k + 1 cells at one distance: the cell itself fell out
    nbrs = idx[others].reshape(len(where), k)
    observed = target[nbrs].sum(axis=1)
    q = (target.sum() - target[where]) / (n - 1)
    return observed - k * q


def tissue_mask(smoothed: np.ndarray, raw: np.ndarray, bin_mm2: float) -> np.ndarray:
    occupied = smoothed[raw > 0]
    mask = smoothed >= MASK_REL * np.median(occupied) if len(occupied) else np.zeros_like(raw, dtype=bool)
    holes = ndimage.binary_fill_holes(mask) & ~mask
    lab, n = ndimage.label(holes)
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * bin_mm2
        mask |= np.isin(lab, 1 + np.flatnonzero(sizes < FILL_HOLE_MM2))
    lab, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * bin_mm2
        mask = np.isin(lab, 1 + np.flatnonzero(sizes >= MIN_PIECE_MM2))
    return mask


def compute(xy_px: np.ndarray, types: list[str], codes: np.ndarray, *, um_per_px: float = UM_PER_PX,
            bin_um: float = BIN_UM, sigma_um: float = SIGMA_UM, k: int = K) -> dict:
    """The candidate fields of one slide; ``xy_px`` level-0 px, ``codes`` index ``types``."""
    xy = np.asarray(xy_px, dtype=np.float64)
    names = np.asarray(types)
    is_s = np.isin(names, STROMAL)[codes]
    is_i = np.isin(names, IMMUNE)[codes]
    is_si = is_s | is_i
    bin_px = bin_um / um_per_px
    sigma = sigma_um / bin_um  # in bins
    grid = make_grid(xy, bin_px, pad_bins=int(np.ceil(3 * sigma)) + 1)
    iy, ix = grid.index(xy)
    bin_mm2 = (bin_um / 1000) ** 2
    n_eff = 4 * np.pi * sigma**2  # bins in the kernel's effective area: smoothed per-bin counts × n_eff = cells

    def smooth(a: np.ndarray) -> np.ndarray:
        return ndimage.gaussian_filter(a, sigma, mode="constant", truncate=3.0) * n_eff

    raw_all = binned(grid, iy, ix)
    n_all = smooth(raw_all)
    n_s = smooth(binned(grid, iy[is_s], ix[is_s]))
    n_i = smooth(binned(grid, iy[is_i], ix[is_i]))
    n_si = n_s + n_i
    mask = tissue_mask(n_all, raw_all, bin_mm2)
    p_s, p_i = is_s.mean(), is_i.mean()

    exc_si = hypergeometric_excess(xy, is_si, is_si, k)
    exc_is = hypergeometric_excess(xy, is_s, is_i, k)
    sum_si = smooth(binned(grid, iy[is_si], ix[is_si], exc_si))
    sum_is = smooth(binned(grid, iy[is_s], ix[is_s], exc_is))

    with np.errstate(invalid="ignore", divide="ignore"):
        safe_all = np.where(n_all > 0, n_all, np.nan)
        enr_s = np.log2((n_s + PRIOR_CELLS * p_s) / ((n_all + PRIOR_CELLS) * p_s)) if p_s > 0 else np.zeros(grid.shape)
        enr_i = np.log2((n_i + PRIOR_CELLS * p_i) / ((n_all + PRIOR_CELLS) * p_i)) if p_i > 0 else np.zeros(grid.shape)
        fields = {
            "stromal_frac": n_s / safe_all,
            "stromal_immune_frac": n_si / safe_all,
            "si_coloc_excess": sum_si / (k * (n_si + PRIOR_CELLS)),
            "immune_around_stromal": sum_is / (k * (n_s + PRIOR_CELLS)),
            "both_enriched": np.minimum(enr_s, enr_i),
            "density": n_all / n_eff / bin_mm2,
        }
    for name in fields:
        fields[name] = np.where(mask, fields[name], np.nan).astype(np.float32)
    pieces = ndimage.label(mask)[1]
    return {
        "grid": grid, "mask": mask, "fields": fields, "n_pieces": int(pieces),
        "tissue_mm2": float(mask.sum() * bin_mm2), "shares": {"stromal": float(p_s), "immune": float(p_i)},
        "params": {"um_per_px": um_per_px, "bin_um": bin_um, "sigma_um": sigma_um, "k": k,
                   "prior_cells": PRIOR_CELLS, "mask_rel": MASK_REL},
    }


def fraction_field(xy_px: np.ndarray, flag: np.ndarray, grid: Grid, mask: np.ndarray, sigma_um: float,
                   bin_um: float) -> np.ndarray:
    """The smoothed share of flagged cells on a given grid and mask, NaN outside: ``compute``'s fractions without
    the rest, for the nulls (shuffled labels keep the positions, hence the grid and mask)."""
    iy, ix = grid.index(np.asarray(xy_px, dtype=np.float64))
    sigma = sigma_um / bin_um
    smooth = lambda a: ndimage.gaussian_filter(a, sigma, mode="constant", truncate=3.0)  # noqa: E731
    n_all = smooth(binned(grid, iy, ix))
    n_f = smooth(binned(grid, iy[flag], ix[flag]))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mask, n_f / np.where(n_all > 0, n_all, np.nan), np.nan).astype(np.float32)
