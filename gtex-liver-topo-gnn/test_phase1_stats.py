import numpy as np

import persistence_compare as pc
import phase1_stats as ps
import scar_fields as sf


def rings(n=3, size=60, width=2, seed=0):
    """n x n square rings of value 1 on a background of 0.2 with noise, in a field framed by NaN."""
    rng = np.random.default_rng(seed)
    f = 0.2 + 0.01 * rng.standard_normal((n * size + 10, n * size + 10))
    for i in range(n):
        for j in range(n):
            y, x = 5 + i * size + 5, 5 + j * size + 5
            s = size - 10
            f[y:y + s, x:x + width] = f[y:y + s, x + s - width:x + s] = 1.0
            f[y:y + width, x:x + s] = f[y + s - width:y + s, x:x + s] = 1.0
    f[:3], f[-3:], f[:, :3], f[:, -3:] = np.nan, np.nan, np.nan, np.nan
    return f


def test_each_ring_encloses_its_square_and_does_not_touch_the_boundary():
    f = rings()
    h1 = pc.grid_h1(f, sf.Grid((0.0, 0.0), 1.0, f.shape))
    big = ps.enclosed_regions(f, h1[h1["persistence"] > 0.5].reset_index(drop=True), 1.0)
    assert len(big) == 9
    assert np.allclose(big["enclosed_mm2"], 46 * 46, rtol=0.02)
    assert not big["touches_boundary"].any()


def test_a_ring_against_the_tissue_edge_touches_the_boundary():
    f = rings(n=1)
    f[:, :10] = np.nan  # the outside runs right along the ring's left wall (columns 10-11)
    h1 = pc.grid_h1(f, sf.Grid((0.0, 0.0), 1.0, f.shape))
    top = ps.enclosed_regions(f, h1[h1["persistence"] > 0.5].reset_index(drop=True), 1.0)
    assert len(top) == 1 and not top["capped"].iloc[0] and top["touches_boundary"].iloc[0]


def test_h0_sublevel_total_matches_h1_superlevel_total_in_2d():
    f = rings()
    h1 = pc.grid_h1(f, sf.Grid((0.0, 0.0), 1.0, f.shape))
    assert np.isclose(ps.h0_sublevel_total(f), h1.loc[~h1["capped"], "persistence"].sum(), rtol=0.05)


def test_morans_i_is_one_for_a_smooth_ramp_and_near_zero_for_noise():
    ramp = np.tile(np.linspace(0, 1, 50), (50, 1))
    assert ps.morans_i(ramp) > 0.95
    noise = np.random.default_rng(0).standard_normal((80, 80))
    assert abs(ps.morans_i(noise)) < 0.05


def test_islands_count_closed_low_regions_only():
    f = rings()
    assert ps.islands(f, 0.5, 1.0)["n_islands"] == 9


def test_phase_surrogates_keep_the_power_spectrum_and_the_mask():
    f = rings()
    s = ps.phase_surrogate(f, np.random.default_rng(1))
    assert np.array_equal(np.isnan(s), np.isnan(f))
    g = np.where(np.isfinite(f), f, np.nanmean(f))
    t = np.where(np.isfinite(s), s, np.nanmean(f))
    a, b = np.abs(np.fft.rfft2(g - g.mean())), np.abs(np.fft.rfft2(t - g.mean()))
    assert np.corrcoef(a.ravel()[1:], b.ravel()[1:])[0, 1] > 0.9
    assert not np.allclose(s[np.isfinite(s)], f[np.isfinite(f)])


def test_iaaft_surrogates_keep_the_values_and_roughly_the_spectrum():
    f = rings()
    s = ps.iaaft_surrogate(f, np.random.default_rng(2))
    assert np.array_equal(np.isnan(s), np.isnan(f))
    g = np.where(np.isfinite(f), f, np.nanmean(f))
    t = np.where(np.isfinite(s), s, np.nanmean(f))
    a, b = np.abs(np.fft.rfft2(g)), np.abs(np.fft.rfft2(t))
    assert np.corrcoef(a.ravel()[1:], b.ravel()[1:])[0, 1] > 0.9
    assert abs(np.nanmean(s) - np.nanmean(f)) < 0.02 and abs(np.nanstd(s) - np.nanstd(f)) < 0.02


def test_the_dual_ignores_islands_open_to_the_tissue_edge():
    f = rings(n=1)
    f[30:40, :25] = np.nan  # a notch through the ring's left wall opens the island to the outside
    h1 = pc.grid_h1(f, sf.Grid((0.0, 0.0), 1.0, f.shape))
    finite = h1.loc[~h1["capped"], "persistence"]
    assert (finite > 0.5).sum() == 0
    assert np.isclose(ps.h0_sublevel_total(f), finite.sum(), rtol=0.05, atol=0.05)


def test_the_dual_leaves_out_empty_pockets_inside_the_tissue_as_h1_leaves_out_capped_rings():
    f = rings(n=1)
    f[25:30, 25:30] = np.nan  # an empty pocket inside the ring
    h1 = pc.grid_h1(f, sf.Grid((0.0, 0.0), 1.0, f.shape))
    finite = h1.loc[~h1["capped"], "persistence"].sum()
    assert h1["capped"].sum() == 1
    assert np.isclose(ps.h0_sublevel_total(f), finite, rtol=0.05, atol=0.05)
