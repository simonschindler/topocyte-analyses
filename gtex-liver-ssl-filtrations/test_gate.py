"""Tests of gate.py. Run: sbatch --wait run_tests.sbatch test_gate.py"""
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from torch_geometric.data import Data

import gate


def _graph(h, w, ch, rng, smooth=True):
    f = rng.normal(size=(ch, h, w))
    if smooth:
        f = np.stack([ndimage.gaussian_filter(a, 2.0) for a in f])
    pos = np.array([(a, b) for a in range(h) for b in range(w)], dtype=np.int64)
    key = {(a, b): n for n, (a, b) in enumerate(pos)}
    e = [(n, key[(a + da, b + db)]) for n, (a, b) in enumerate(pos) for da, db in ((0, 1), (1, 0), (0, -1), (-1, 0))
         if (a + da, b + db) in key]
    x = f.reshape(ch, -1).T.astype(np.float32)
    return Data(x=torch.from_numpy(x), edge_index=torch.tensor(e).T, pos=torch.from_numpy(pos),
                piece=torch.zeros(len(pos), dtype=torch.long), slide=f"S{rng.integers(1e9)}")


def test_seam_uses_unapplied_draw():
    rng = np.random.default_rng(0)
    g = _graph(8, 8, 3, rng)
    n, E = g.x.shape[0], g.edge_index.shape[1]
    seam_a = np.zeros(E, bool); seam_a[: E // 2] = True
    seam_b = np.zeros(E, bool); seam_b[E // 2:] = True
    calls = []

    def fake(pos, piece, scale, rng_, edges):
        calls.append(1)
        if len(calls) % 2 == 1:
            return np.arange(n)[::-1].copy(), 1.0, seam_a
        return np.arange(n), 1.0, seam_b

    df = gate.gate_rows("fm", fake, 3, 0, data=[g])
    assert len(calls) == 2
    x, e = g.x.numpy(), g.edge_index.numpy()
    cols = [c for c in df.columns if c.startswith("s_")]
    real = df[df.label == 1][cols].to_numpy()[0]
    null = df[df.label == 0][cols].to_numpy()[0]
    assert np.allclose(real, gate.smooth_stats(x, e, seam_b))
    assert np.allclose(null, gate.smooth_stats(x[::-1], e, seam_a))


def test_gate_detects_full_shuffle():
    rng = np.random.default_rng(1)
    data = [_graph(30, 30, 3, rng) for _ in range(40)]

    def shuffle(pos, piece, scale, rng_, edges):
        return rng_.permutation(len(pos)), 1.0, np.zeros(np.asarray(edges).shape[1], bool)

    def identity(pos, piece, scale, rng_, edges):
        return np.arange(len(pos)), 1.0, np.zeros(np.asarray(edges).shape[1], bool)

    assert gate.gate_auroc(gate.gate_rows("fm", shuffle, 1, 0, data=data)) > 0.9
    assert abs(gate.gate_auroc(gate.gate_rows("fm", identity, 1, 0, data=data)) - 0.5) <= 0.15


def test_select_smallest_passing():
    g = pd.DataFrame([
        dict(graph="fm", null="block", scale=3, auroc=0.7), dict(graph="fm", null="block", scale=6, auroc=0.58),
        dict(graph="fm", null="disk", scale=3, auroc=0.55), dict(graph="fm", null="block", scale=12, auroc=0.5),
        dict(graph="comp", null="block", scale=3, auroc=0.9), dict(graph="comp", null="disk", scale=6, auroc=0.8)])
    s = gate.select(g)
    assert s["fm"]["null"] == "block" and s["fm"]["scale"] == 6   # 6 tiles; disk r=3 is 7 tiles across
    assert s["comp"] is None
