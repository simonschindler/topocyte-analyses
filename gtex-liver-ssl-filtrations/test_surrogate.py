"""Tests of the seam-free surrogate null (surrogate.py) and its use in the gate. Run: slurm-pytest test_surrogate.py"""
import json

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from torch_geometric.data import Data

import gate
import nulls
import surrogate


def _lattice(h, w):
    pos = np.array([(a, b) for a in range(h) for b in range(w)], dtype=np.int64)
    key = {(a, b): n for n, (a, b) in enumerate(pos)}
    e = [(n, key[(a + da, b + db)]) for n, (a, b) in enumerate(pos) for da, db in ((0, 1), (1, 0), (0, -1), (-1, 0))
         if (a + da, b + db) in key]
    return pos, np.array(e).T


def _smooth(h, w, ch, rng, sigma=2.0):
    f = np.stack([ndimage.gaussian_filter(a, sigma) for a in rng.normal(size=(ch, h, w))])
    return f.reshape(ch, -1).T


def _moran(x, e):
    z = x - x.mean(0)
    return len(x) / e.shape[1] * (z[e[0]] * z[e[1]]).sum(0) / (z ** 2).sum(0)


def test_marginals_exact_per_piece():
    rng = np.random.default_rng(0)
    pos, _ = _lattice(20, 30)
    piece = (pos[:, 1] >= 15).astype(np.int64)
    x = _smooth(20, 30, 4, rng)
    y = surrogate.iaaft(x, pos, piece, 10, np.random.default_rng(1))
    assert y.shape == x.shape
    for p in (0, 1):
        m = piece == p
        np.testing.assert_allclose(np.sort(y[m], 0), np.sort(x[m], 0))


def test_keeps_autocorrelation_and_changes_layout():
    rng = np.random.default_rng(2)
    pos, e = _lattice(40, 40)
    x = _smooth(40, 40, 3, rng)
    y = surrogate.iaaft(x, pos, np.zeros(len(pos), np.int64), 20, np.random.default_rng(3))
    assert np.abs(_moran(y, e) - _moran(x, e)).max() < 0.05
    assert max(abs(np.corrcoef(x[:, j], y[:, j])[0, 1]) for j in range(3)) < 0.5


def test_keeps_cross_channel_correlation():
    rng = np.random.default_rng(4)
    pos, _ = _lattice(40, 40)
    a = _smooth(40, 40, 2, rng)
    x = np.column_stack([a[:, 0], 0.8 * a[:, 0] + 0.6 * a[:, 1]])
    r = np.corrcoef(x.T)[0, 1]
    y = surrogate.iaaft(x, pos, np.zeros(len(pos), np.int64), 20, np.random.default_rng(5))
    assert abs(np.corrcoef(y.T)[0, 1] - r) < 0.1


def test_irregular_mask_and_tiny_piece():
    rng = np.random.default_rng(6)
    pos, _ = _lattice(30, 30)
    keep = ((pos - 15) ** 2).sum(1) < 14 ** 2
    pos = np.vstack([pos[keep], [[40, 40], [40, 41]]])
    piece = np.r_[np.zeros(keep.sum(), np.int64), [1, 1]]
    x = rng.normal(size=(len(pos), 3))
    y = surrogate.iaaft(x, pos, piece, 5, np.random.default_rng(7))
    assert np.isfinite(y).all()
    np.testing.assert_allclose(np.sort(y[piece == 1], 0), np.sort(x[piece == 1], 0))


def test_reproducible():
    rng = np.random.default_rng(8)
    pos, _ = _lattice(16, 16)
    x = _smooth(16, 16, 2, rng)
    z = np.zeros(len(pos), np.int64)
    a = surrogate.iaaft(x, pos, z, 5, np.random.default_rng(9))
    b = surrogate.iaaft(x, pos, z, 5, np.random.default_rng(9))
    np.testing.assert_array_equal(a, b)


def test_gate_rows_with_surrogate_have_no_seam():
    rng = np.random.default_rng(10)
    pos, e = _lattice(12, 12)
    x = _smooth(12, 12, 3, rng).astype(np.float32)
    g = Data(x=torch.from_numpy(x), edge_index=torch.from_numpy(e), pos=torch.from_numpy(pos),
             piece=torch.zeros(len(pos), dtype=torch.long), slide="S1")
    df = gate.gate_rows("fm", "iaaft", 5, 0, data=[g])
    assert sorted(df["label"]) == [0, 1] and (df["share"] == 1.0).all()
    C = 3
    assert (df[f"s_{1 + C}"] == 0).all()          # seam contrast: no seam edges in either row
    real = df[df.label == 1].iloc[0]
    assert real["s_0"] == np.linalg.norm(x[e[0]].astype(float) - x[e[1]], axis=1).mean()


def test_select_prefers_exact_nulls():
    gt = pd.DataFrame([dict(graph="fm", null="iaaft", scale=10, auroc=0.52),
                       dict(graph="fm", null="block", scale=12, auroc=0.59),
                       dict(graph="comp", null="iaaft", scale=1, auroc=0.58),
                       dict(graph="comp", null="iaaft", scale=10, auroc=0.55)])
    sel = gate.select(gt)
    assert sel["fm"]["null"] == "block"
    assert sel["comp"] == {"graph": "comp", "null": "iaaft", "scale": 10, "auroc": 0.55}
    json.dumps(sel)


def test_surrogate_registered():
    assert "iaaft" in nulls.SURROGATES and "iaaft" in nulls.SCALES
