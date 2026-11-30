import numpy as np
import pandas as pd
import pytest

import vlm_fields as vf


def tiles(offsets=((0.0, 0.0), (5000.0 + 113, 40.0))):
    rows, tid = [], 0
    for piece, (ox, oy) in enumerate(offsets):
        for i in range(4):
            for j in range(3):
                rows.append({"tile_id": tid, "tissue_id": piece, "minx": ox + i * vf.TILE_PX, "miny": oy + j * vf.TILE_PX})
                tid += 1
    return pd.DataFrame(rows)


def test_each_piece_is_its_own_lattice_with_its_scores_in_place():
    t = tiles()
    scores = {int(r.tile_id): float(r.tile_id) for r in t.itertuples()}
    ps = vf.pieces(t, scores)
    assert [p.field.shape for p in ps] == [(3, 4), (3, 4)]
    assert ps[1].origin_px == (5113.0, 40.0)
    assert ps[0].field[2, 1] == 1 * 3 + 2  # tile i=1, j=2


def test_tiles_off_the_lattice_are_refused():
    t = tiles()
    t.loc[0, "minx"] += 10
    with pytest.raises(ValueError):
        vf.pieces(t, {})


def test_masked_smoothing_keeps_the_mask_and_a_constant_field():
    f = np.full((6, 6), 2.0)
    f[0, :] = np.nan
    s = vf.smooth(f, 1.0)
    assert np.array_equal(np.isnan(s), np.isnan(f)) and np.allclose(s[1:], 2.0)


def test_the_display_raster_puts_each_piece_at_its_offset():
    t = tiles()
    ps = vf.pieces(t, {int(r.tile_id): float(r.tissue_id + 1) for r in t.itertuples()})
    raster, origin, bin_px = vf.display_raster(ps, sub=4)
    assert origin == (0.0, 0.0) and bin_px == vf.TILE_PX / 4
    assert raster[0, 0] == 1.0
    ox = int(round(5113.0 / bin_px))
    oy = int(round(40.0 / bin_px))
    assert raster[oy, ox] == 2.0 and np.isnan(raster[0, ox])
