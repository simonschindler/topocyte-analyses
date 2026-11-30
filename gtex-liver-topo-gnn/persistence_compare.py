"""H1 of the superlevel sets of the stromal + immune fraction, on the grid and on the cells, for the dev-set comparison.

Grid: the field of scar_fields.py (``stromal_immune_frac``), GUDHI cubical persistence of -field (superlevel sets of
the field are sublevel sets of -field). Bins outside the tissue mask enter last; a class that only dies when they
enter (a ring around a lumen or around the outside) has its death capped at the lowest in-tissue value and is
flagged ``capped``.

Cells: each cell's value is the S∪I share among itself and its k - 1 nearest others. The complex is the Delaunay
triangulation of the cells without the triangles whose circumradius exceeds ``radius_um`` (acellular gaps wider
than that, outside and lumens, stay holes), filtered lower-star by -value: a simplex enters with its lowest vertex
value. Classes that never die (holes of the complex) are counted apart as essential.

Both return one row per finite H1 class: birth and death as field values (birth > death: a ring of high S∪I
fraction appears at its weakest point's value and is filled at the lowest value inside it), persistence, and the
death location in level-0 px (the enclosed island's lowest point: a nodule's least scarred bin).
"""
from __future__ import annotations

import gudhi
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, cKDTree

from scar_fields import Grid


def grid_h1(field: np.ndarray, grid: Grid) -> pd.DataFrame:
    inside = np.isfinite(field)
    lowest = float(np.nanmin(field))
    f = np.where(inside, -field, -lowest + 1.0)  # outside enters after every tissue bin
    cc = gudhi.CubicalComplex(top_dimensional_cells=f)
    cc.compute_persistence(homology_coeff_field=2, min_persistence=0)
    regular = cc.cofaces_of_persistence_pairs()[0]
    pairs = regular[1] if len(regular) > 1 else np.empty((0, 2), dtype=np.int64)
    flat = f.ravel(order="F")  # GUDHI indexes top-dimensional cells in Fortran order
    birth, death = -flat[pairs[:, 0]], -flat[pairs[:, 1]]
    capped = ~inside.ravel(order="F")[pairs[:, 1]]
    death = np.where(capped, lowest, death)
    rows, cols = np.unravel_index(pairs[:, 1], field.shape, order="F")
    return pd.DataFrame({
        "birth": birth, "death": death, "persistence": birth - death, "capped": capped, "row": rows, "col": cols,
        "x_px": grid.origin_px[0] + (cols + 0.5) * grid.bin_px, "y_px": grid.origin_px[1] + (rows + 0.5) * grid.bin_px,
    }).query("persistence > 0").reset_index(drop=True)


def cell_values(xy: np.ndarray, is_si: np.ndarray, k: int) -> np.ndarray:
    idx = cKDTree(xy).query(xy, k=min(k, len(xy)), workers=4)[1]
    return is_si[idx].mean(axis=1)


def kept_triangles(xy_um: np.ndarray, radius_um: float) -> np.ndarray:
    tri = Delaunay(xy_um).simplices
    a, b, c = (xy_um[tri[:, i]] for i in range(3))
    la, lb, lc = np.hypot(*(b - c).T), np.hypot(*(a - c).T), np.hypot(*(a - b).T)
    area2 = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])  # twice the area
    with np.errstate(divide="ignore", invalid="ignore"):
        circumradius = la * lb * lc / (2 * area2)
    return tri[np.isfinite(circumradius) & (circumradius <= radius_um)]


def cell_h1(xy_px: np.ndarray, value: np.ndarray, um_per_px: float, radius_um: float) -> tuple[pd.DataFrame, int]:
    tri = kept_triangles(xy_px * um_per_px, radius_um)
    st = gudhi.SimplexTree()
    st.insert_batch(np.arange(len(value))[None, :], -value)
    edges = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), axis=1), axis=0)
    st.insert_batch(edges.T, np.maximum(-value[edges[:, 0]], -value[edges[:, 1]]))
    st.insert_batch(np.sort(tri, axis=1).T, (-value[tri]).max(axis=1))
    st.compute_persistence(homology_coeff_field=2, min_persistence=0, persistence_dim_max=False)
    births, deaths, xs, ys, essential = [], [], [], [], 0
    for born, dies in st.persistence_pairs():
        if len(born) != 2:
            continue
        if not dies:
            essential += 1
            continue
        b, d = -st.filtration(born), -st.filtration(dies)
        if b - d <= 0:
            continue
        top = max(dies, key=lambda v: -value[v])  # the vertex that brings the triangle in: the lowest-valued one
        births.append(b), deaths.append(d), xs.append(xy_px[top, 0]), ys.append(xy_px[top, 1])
    out = pd.DataFrame({"birth": births, "death": deaths, "x_px": xs, "y_px": ys})
    out["persistence"] = out["birth"] - out["death"]
    out["capped"] = False
    return out, essential


def summarise(h1: pd.DataFrame, tissue_mm2: float, thresholds=(0.1, 0.2)) -> dict:
    finite = h1[~h1["capped"]]
    out = {"total_pers_per_mm2": finite["persistence"].sum() / tissue_mm2, "n_capped": int(h1["capped"].sum()),
           "total_pers_per_mm2_with_capped": h1["persistence"].sum() / tissue_mm2}
    for t in thresholds:
        out[f"n_per_mm2_pers_ge_{t}"] = int((finite["persistence"] >= t).sum()) / tissue_mm2
    return out
