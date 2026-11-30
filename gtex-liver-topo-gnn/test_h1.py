"""H1 by duality (togl_persistence.h1_pairs) against gudhi's vertex-based cubical complex."""
import gudhi
import numpy as np

import togl_persistence as tp


def ours(img, mask):
    rr, cc = np.nonzero(mask)
    f = img[rr, cc] + 1e-9 * np.arange(len(rr))
    e8, border = tp.dual_edges(np.stack([rr, cc], 1))
    killer, _ = tp.h1_pairs(f, e8, border)
    killer = killer[:, 0]
    bars = [(f[killer[v]], f[v]) for v in range(len(f)) if killer[v] != v and f[v] > f[killer[v]]]
    return sorted(np.round(bars, 9).tolist()), f, rr, cc


def ref(f, rr, cc, shape):
    big = 1e6
    img = np.full(shape, big)
    img[rr, cc] = f
    cx = gudhi.CubicalComplex(vertices=img)
    cx.compute_persistence(homology_coeff_field=2, min_persistence=-1)
    bars = [tuple(b) for b in cx.persistence_intervals_in_dimension(1)
            if b[1] < big / 10 and b[0] < big / 10 and b[1] > b[0]]
    return sorted(np.round(bars, 9).tolist())


def check(img, mask):
    a, f, rr, cc = ours(img, mask)
    # gudhi treats the image edge as absent cells; pad by one ring of missing cells so both agree on the outside
    pad = np.pad(np.zeros(mask.shape), 1)
    b = ref(f, rr + 1, cc + 1, pad.shape)
    assert a == b, (len(a), len(b))
    return len(a)


def test_full_rectangles():
    rng = np.random.default_rng(1)
    total = 0
    for _ in range(20):
        img = rng.random((rng.integers(4, 20), rng.integers(4, 20)))
        total += check(img, np.ones(img.shape, bool))
    assert total > 20


def test_masks_with_gaps_and_pieces():
    rng = np.random.default_rng(2)
    total = 0
    for _ in range(30):
        h, w = rng.integers(6, 25, 2)
        img = rng.random((h, w))
        mask = rng.random((h, w)) > 0.12
        mask[:, w // 2] &= rng.random() > 0.5  # sometimes a full cut: two pieces
        total += check(img, mask)
    assert total > 20


def test_ring_around_a_peak():
    img = np.linspace(0, 1, 49).reshape(7, 7)  # a ramp encloses nothing
    a, *_ = ours(img, np.ones((7, 7), bool))
    assert len(a) == 0
    img = np.full((7, 7), 0.9)
    img[1:6, 1:6] = 0.1  # low ring
    img[2:5, 2:5] = 0.8  # high interior
    a, *_ = ours(img, np.ones((7, 7), bool))
    assert len(a) == 1 and abs(a[0][0] - 0.1) < 1e-6 and abs(a[0][1] - 0.8) < 1e-6


def test_hole_around_a_gap_is_ignored():
    img = np.full((7, 7), 0.1)
    img[3, 2:5] = 0.8
    mask = np.ones((7, 7), bool)
    mask[3, 3] = False  # a gap inside the high region: the region touches it and never closes
    a, *_ = ours(img, mask)
    assert len(a) == 0
