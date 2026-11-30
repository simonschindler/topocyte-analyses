import numpy as np

import persistence_compare as pc
import scar_fields as sf
from test_scar_fields import TYPES, ring_tissue


def test_one_ring_on_the_grid_is_one_persistent_class_dying_inside_it():
    xy, codes, _ = ring_tissue()
    out = sf.compute(xy, TYPES, codes)
    h1 = pc.grid_h1(out["fields"]["stromal_immune_frac"], out["grid"])
    top = h1.sort_values("persistence").iloc[-1]
    assert top["persistence"] > 0.5 and not top["capped"]
    assert (h1["persistence"] > 0.2).sum() == 1
    centre_um = np.hypot(top["x_px"] * sf.UM_PER_PX - 1500, top["y_px"] * sf.UM_PER_PX - 1500)
    assert centre_um < 900  # dies inside the ring (radius 1 mm)


def test_a_ring_around_a_lumen_is_capped_not_infinite():
    field = np.full((9, 9), 0.1)
    field[2:7, 2:7] = 0.8
    field[4, 4] = np.nan  # a hole in the tissue mask inside the ring
    h1 = pc.grid_h1(field, sf.Grid((0.0, 0.0), 1.0, field.shape))
    assert len(h1) == 1 and h1["capped"].all() and np.isclose(h1["death"].iloc[0], 0.1)


def test_one_ring_on_the_cells_is_one_persistent_class_too():
    xy, codes, _ = ring_tissue()
    is_si = np.isin(np.array(TYPES), sf.STROMAL + sf.IMMUNE)[codes]
    value = pc.cell_values(xy, is_si, 15)
    h1, essential = pc.cell_h1(xy, value, sf.UM_PER_PX, 50.0)
    assert essential == 0
    assert (h1["persistence"] > 0.5).sum() == 1


def test_wide_triangles_are_dropped():
    xy = np.array([[0, 0], [10, 0], [0, 10], [1000, 1000]], dtype=float)
    kept = pc.kept_triangles(xy, 20.0)
    assert kept.shape[0] == 1 and set(kept[0]) == {0, 1, 2}
