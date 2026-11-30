import numpy as np

import scar_fields as sf

TYPES = ["Epithelial", "Fibroblasts", "Lymphocytes", "Endothelial Cell"]


def ring_tissue(seed=0, immune_in_ring=True):
    """A 3 mm square of hepatocytes on a jittered lattice with a ring (radius 1 mm, 150 µm wide) of stromal cells,
    half of them lymphocytes if ``immune_in_ring``; plus a few lymphocytes scattered in the parenchyma."""
    rng = np.random.default_rng(seed)
    step_um = 20.0
    g = np.arange(0, 3000, step_um)
    xy_um = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) + rng.uniform(-5, 5, (len(g) ** 2, 2))
    r = np.hypot(*(xy_um - 1500).T)
    ring = np.abs(r - 1000) < 75
    codes = np.zeros(len(xy_um), dtype=np.int64)
    codes[ring] = 1
    if immune_in_ring:
        codes[ring & (rng.random(len(xy_um)) < 0.5)] = 2
    codes[~ring & (rng.random(len(xy_um)) < 0.02)] = 2
    return xy_um / sf.UM_PER_PX, codes, r


def at(out, xy_px):
    iy, ix = out["grid"].index(np.atleast_2d(xy_px))
    return {name: f[iy, ix] for name, f in out["fields"].items()}


def test_the_ring_is_high_and_the_parenchyma_low_in_every_candidate():
    xy, codes, r = ring_tissue()
    out = sf.compute(xy, TYPES, codes)
    on_ring = np.array([[2500.0, 1500.0]]) / sf.UM_PER_PX
    inside = np.array([[1500.0, 1500.0]]) / sf.UM_PER_PX
    hi, lo = at(out, on_ring), at(out, inside)
    for name in ("stromal_frac", "stromal_immune_frac", "si_coloc_excess", "immune_around_stromal", "both_enriched"):
        assert hi[name] > lo[name] + 0.1, name
    assert abs(lo["si_coloc_excess"]) < 0.05 and lo["both_enriched"] < 0
    assert out["n_pieces"] == 1 and 8 < out["tissue_mm2"] < 10.5


def test_immune_fields_need_immune_cells_in_the_scar():
    xy, codes, _ = ring_tissue(immune_in_ring=False)
    out = sf.compute(xy, TYPES, codes)
    on_ring = at(out, np.array([[2500.0, 1500.0]]) / sf.UM_PER_PX)
    assert on_ring["stromal_frac"] > 0.5
    assert on_ring["immune_around_stromal"] < 0.01 and on_ring["both_enriched"] < 0


def test_the_density_field_is_cells_per_mm2_and_nan_outside_the_mask():
    xy, codes, _ = ring_tissue()
    out = sf.compute(xy, TYPES, codes)
    centre = at(out, np.array([[1500.0, 1500.0]]) / sf.UM_PER_PX)["density"]
    assert abs(centre - 1e6 / 20.0**2) / 2500 < 0.05  # one cell per 20 µm square
    far = np.array([[out["grid"].origin_px[0] + 1, out["grid"].origin_px[1] + 1]])
    assert np.isnan(at(out, far)["density"]) and not out["mask"][0, 0]


def test_hypergeometric_excess_is_zero_on_average_under_random_labels():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 1000, (20000, 2))
    target = rng.random(20000) < 0.2
    excess = sf.hypergeometric_excess(xy, target, target, 15)
    assert abs(excess.mean()) < 0.05 and len(excess) == target.sum()


def test_the_grid_index_matches_its_origin_and_bin():
    grid = sf.Grid((-100.0, 50.0), 10.0, (5, 5))
    iy, ix = grid.index(np.array([[-100.0, 50.0], [-90.5, 69.9]]))
    assert ix.tolist() == [0, 0] and iy.tolist() == [0, 1]


def test_the_fraction_field_repeats_computes_stromal_immune_fraction():
    xy, codes, _ = ring_tissue()
    out = sf.compute(xy, TYPES, codes)
    flag = np.isin(np.array(TYPES), sf.STROMAL + sf.IMMUNE)[codes]
    again = sf.fraction_field(xy, flag, out["grid"], out["mask"], sf.SIGMA_UM, sf.BIN_UM)
    np.testing.assert_allclose(again, out["fields"]["stromal_immune_frac"], rtol=1e-5, equal_nan=True)
