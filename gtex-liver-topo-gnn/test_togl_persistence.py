from collections import Counter

import gudhi
import numpy as np
import pytest

import togl_persistence as tp


def grid_edges(h, w):
    idx = np.arange(h * w).reshape(h, w)
    e = [np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()]), np.stack([idx[:-1].ravel(), idx[1:].ravel()])]
    return np.concatenate(e, axis=1)


def gudhi_pairs(f, edges):
    st = gudhi.SimplexTree()
    for v, x in enumerate(f):
        st.insert([v], x)
    for u, v in edges.T:
        st.insert([int(u), int(v)], max(f[u], f[v]))
    st.compute_persistence(min_persistence=-1)
    return [(b, d) for dim, (b, d) in st.persistence() if dim == 0]


@pytest.mark.parametrize("seed", range(5))
def test_finite_pairs_match_gudhi_on_random_grids(seed):
    rng = np.random.default_rng(seed)
    h, w = 12, 15
    f = rng.random(h * w)
    edges = grid_edges(h, w)
    death = tp.death_vertices(f, edges)[:, 0]
    ours = Counter((round(f[v], 12), round(f[d], 12)) for v, d in enumerate(death) if f[d] > f[v])
    theirs = gudhi_pairs(f, edges)
    finite = Counter((round(b, 12), round(d, 12)) for b, d in theirs if np.isfinite(d) and d > b)
    # our essential class dies at the graph maximum instead of infinity
    ess = [b for b, d in theirs if not np.isfinite(d)]
    assert len(ess) == 1
    ours[(round(ess[0], 12), round(f.max(), 12))] -= 1
    ours += Counter()
    assert ours == finite


def test_a_batch_of_disjoint_graphs_gives_each_its_own_essential_class():
    rng = np.random.default_rng(1)
    f = rng.random(2 * 20)
    e1 = grid_edges(4, 5)
    edges = np.concatenate([e1, e1 + 20], axis=1)
    batch = np.repeat([0, 1], 20)
    death = tp.death_vertices(np.stack([f, -f], 1), edges, batch)
    for j, g in enumerate((f, -f)):
        for b in (0, 1):
            part = np.arange(20) + 20 * b
            gmax = part[np.argmax(g[part])]
            gmin = part[np.argmin(g[part])]
            assert death[gmin, j] == gmax
    alone = tp.death_vertices(f[:20], e1)[:, 0]
    assert np.array_equal(death[:20, 0], alone)


def test_an_island_of_low_values_is_one_long_class():
    f = np.full((7, 7), 1.0)
    f[2:5, 2:5] = 0.2
    f[0, 0] = 0.0  # the global minimum, elsewhere
    f = f.ravel() + np.arange(49) * 1e-6
    death = tp.death_vertices(f, grid_edges(7, 7))[:, 0]
    pers = f[death] - f
    assert (pers > 0.5).sum() == 2  # the island and the essential class


def test_tie_fraction():
    assert tp.tie_fraction(np.array([1.0, 1.0, 2.0, 3.0])) == 0.5
