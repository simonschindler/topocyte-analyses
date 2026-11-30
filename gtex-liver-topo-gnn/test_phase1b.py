import numpy as np

import phase1b as pb
import vlm_fields as vf
from test_vlm_fields import tiles


def test_rank_normalisation_maps_to_quantiles_and_keeps_order():
    r = pb.normalise({1: 5.0, 2: -1.0, 3: 2.0}, "rank")
    assert r == {1: 1.0, 2: 0.0, 3: 0.5}
    assert pb.normalise({1: 5.0}, "raw") == {1: 5.0}


def test_a_ring_of_high_tiles_is_one_persistent_class_per_piece():
    t = tiles(offsets=((0.0, 0.0),))
    big = []
    for i in range(7):
        for j in range(7):
            big.append({"tile_id": i * 7 + j, "tissue_id": 0, "minx": i * vf.TILE_PX, "miny": j * vf.TILE_PX})
    import pandas as pd
    t = pd.DataFrame(big)
    ring = {int(r.tile_id): (1.0 if (r.minx // vf.TILE_PX in (1, 5) or r.miny // vf.TILE_PX in (1, 5))
            and 1 <= r.minx // vf.TILE_PX <= 5 and 1 <= r.miny // vf.TILE_PX <= 5 else 0.0) for r in t.itertuples()}
    pieces = vf.pieces(t, ring)
    primary, secondary = pb.summary(pieces, 0.5)
    assert np.isclose(primary * pb.area_mm2(pieces), 1.0) and np.isclose(secondary * pb.area_mm2(pieces), 1.0)
