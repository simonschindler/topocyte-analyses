"""Per-slide statistics of Phase 1 (prompt 4.3 and 4.4): pure functions on a grid field, tested on synthetic fields.

A field is a 2-D array, NaN outside the tissue mask. H1 classes come from ``persistence_compare.grid_h1``
(superlevel sets: rings of high stromal + immune fraction).
"""
from __future__ import annotations

import gudhi
import numpy as np
import pandas as pd
from scipy import ndimage

BOUNDARY_BINS = 4  # a class touches the boundary if its enclosed region, grown by this many bins (200 µm, the
# width of a smoothed ring wall at sigma 100 µm), meets the outside: its ring runs along the tissue edge


def enclosed_regions(field: np.ndarray, h1: pd.DataFrame, bin_mm2: float, boundary_bins: int = BOUNDARY_BINS) -> pd.DataFrame:
    """Of each finite H1 class: the area of the region it encloses (the parenchyma island when the ring closes: the
    4-connected component of {field < birth} holding the death bin, the island's lowest point; in the dual
    sublevel H0 this is the island at its death threshold, prompt 4.3) and whether that region, grown by
    ``BOUNDARY_BINS``, meets the outside of the tissue mask. Capped classes enclose the outside: area NaN, touching."""
    inside = np.isfinite(field)
    outside_near = ndimage.binary_dilation(~inside, iterations=boundary_bins)
    area = np.full(len(h1), np.nan)
    touches = np.ones(len(h1), dtype=bool)
    filled = np.where(inside, field, np.inf)
    for birth, rows in h1[~h1["capped"]].groupby("birth").groups.items():
        lab = ndimage.label(filled < birth)[0]
        for i in rows:
            region = lab == lab[h1.at[i, "row"], h1.at[i, "col"]]
            area[i] = region.sum() * bin_mm2
            touches[i] = bool((region & outside_near).any())
    return h1.assign(enclosed_mm2=area, touches_boundary=touches)


def h0_sublevel_total(field: np.ndarray) -> float:
    """Total finite H0 persistence of the sublevel sets (islands of low fraction), outside entering last: in 2-D the
    dual of the superlevel H1 (the consistency check of prompt 4.3). The superlevel sets are built from bins with
    their corners (8-connected), so their complement is 4-connected: the sublevel complex takes the bins as vertices
    joined by edges (GUDHI's vertex construction), which is 4-connected. The outside counts as low here as in
    ``grid_h1`` (it enters first): an island open to the tissue edge is no ring. A bar born in the outside (an
    empty pocket inside the tissue, its own outside region until it merges with another) is left out: it is the dual
    of a capped H1 class, a ring around the pocket, which ``grid_h1`` flags and the totals leave out too."""
    inside = np.isfinite(field)
    outside = np.nanmin(field) - 1.0
    f = np.where(inside, field, outside)
    cc = gudhi.CubicalComplex(vertices=f)
    cc.compute_persistence(homology_coeff_field=2, min_persistence=0)
    bars = cc.persistence_intervals_in_dimension(0)
    top = np.nanmax(field)
    finite = bars[np.isfinite(bars[:, 1]) & (bars[:, 0] > outside)]
    return float(np.sum(np.minimum(finite[:, 1], top) - finite[:, 0]))


def morans_i(field: np.ndarray) -> float:
    """Moran's I with rook neighbours among the bins inside the mask."""
    inside = np.isfinite(field)
    z = np.where(inside, field - np.nanmean(field), 0.0)
    num, w = 0.0, 0
    for a, b, ma, mb in ((z[1:], z[:-1], inside[1:], inside[:-1]), (z[:, 1:], z[:, :-1], inside[:, 1:], inside[:, :-1])):
        pair = ma & mb
        num += 2 * float((a * b)[pair].sum())
        w += 2 * int(pair.sum())
    n = int(inside.sum())
    return n / w * num / float((z[inside] ** 2).sum()) if w else np.nan


def islands(field: np.ndarray, threshold: float, bin_mm2: float, min_mm2: float = 0.05) -> dict:
    """Fixed-threshold morphometry: the 4-connected regions of {field < threshold} inside the mask that do not meet
    the outside and are at least ``min_mm2``: their number and median area. No persistence."""
    inside = np.isfinite(field)
    low = inside & (np.where(inside, field, np.inf) < threshold)
    lab, n = ndimage.label(low)
    if not n:
        return {"n_islands": 0, "median_island_mm2": np.nan}
    near_out = ndimage.binary_dilation(~inside)
    edge = np.unique(lab[near_out & low])
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * bin_mm2
    keep = [s for i, s in enumerate(sizes, start=1) if i not in set(edge) and s >= min_mm2]
    return {"n_islands": len(keep), "median_island_mm2": float(np.median(keep)) if keep else np.nan}


def phase_surrogate(field: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A surrogate with the field's power spectrum and random Fourier phases (prompt test 4). The outside is filled
    with the in-tissue mean before the transform and is NaN again after it."""
    inside = np.isfinite(field)
    mean = float(np.nanmean(field))
    g = np.where(inside, field, mean) - mean
    amplitude = np.abs(np.fft.rfft2(g))
    phases = np.angle(np.fft.rfft2(rng.standard_normal(g.shape)))  # Hermitian-consistent random phases
    out = np.fft.irfft2(amplitude * np.exp(1j * phases), s=g.shape) + mean
    return np.where(inside, out, np.nan)


def iaaft_surrogate(field: np.ndarray, rng: np.random.Generator, iterations: int = 50) -> np.ndarray:
    """An iterative amplitude-adjusted Fourier surrogate (Schreiber & Schmitz 1996): the field's power spectrum
    (approximately) and its exact distribution of values, with random phases. Outside filled with the in-tissue mean
    for the transforms, NaN again after."""
    inside = np.isfinite(field)
    g = np.where(inside, field, float(np.nanmean(field)))
    amplitude = np.abs(np.fft.rfft2(g))
    ranked = np.sort(g, axis=None)
    s = rng.permutation(g.ravel()).reshape(g.shape)
    for _ in range(iterations):
        spec = np.fft.rfft2(s)
        s = np.fft.irfft2(amplitude * np.exp(1j * np.angle(spec)), s=g.shape)
        order = np.argsort(s, axis=None)
        s = np.empty(g.size)
        s[order] = ranked
        s = s.reshape(g.shape)
    return np.where(inside, s, np.nan)


def total_persistence(h1: pd.DataFrame, area_mm2: float, tau: float = 0.0, drop_touching: bool = False) -> float:
    rows = h1[~h1["capped"] & (h1["persistence"] >= tau)]
    if drop_touching:
        rows = rows[~rows["touches_boundary"]]
    return float(rows["persistence"].sum() / area_mm2)
