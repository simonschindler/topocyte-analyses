"""Tests of ssl_model.py. Run: sbatch --wait run_tests.sbatch test_ssl_model.py"""
import numpy as np
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_undirected

import nulls
import ssl_config  # noqa: F401  (puts ../gtex-liver-topo-gnn on the path)
import togl_persistence as tp
from ssl_model import SSLNet, decorrelation


def graph(h=12, w=12, d=64, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.array([(a, b) for a in range(h) for b in range(w)], dtype=np.int64)
    piece = np.zeros(len(pos), np.int64)
    key = {(a, b): n for n, (a, b) in enumerate(pos)}
    e = [(n, key[(a + da, b + db)]) for n, (a, b) in enumerate(pos) for da, db in ((0, 1), (1, 0)) if (a + da, b + db) in key]
    e8, border = tp.dual_edges(pos, piece)
    return Data(x=torch.tensor(rng.normal(size=(len(pos), d)), dtype=torch.float32),
                edge_index=to_undirected(torch.tensor(e).T), edge_index8=torch.from_numpy(e8),
                border=torch.from_numpy(border), pos=torch.from_numpy(pos), piece=torch.from_numpy(piece))


def test_pointwise_has_no_convs():
    assert len(SSLNet(64).convs) == 0
    assert len(SSLNet(64, gin_layers=1).convs) == 1


def test_pointwise_same_values():
    torch.manual_seed(0)
    g = graph()
    perm, _, _ = nulls.block_permute(g.pos.numpy(), g.piece.numpy(), 3, np.random.default_rng(0), g.edge_index.numpy())
    n = g.clone()
    n.x = g.x[torch.from_numpy(perm)]
    m = SSLNet(64).eval()
    with torch.no_grad():
        a, b = m.filtrations(g).numpy(), m.filtrations(n).numpy()
    assert not np.allclose(a, b)                      # arrangement differs...
    assert np.allclose(np.sort(a, 0), np.sort(b, 0), atol=1e-5)   # ...the multiset of values does not


def test_logit_shape_and_grad():
    torch.manual_seed(0)
    batch = Batch.from_data_list([graph(seed=s) for s in range(4)])
    for mode in ("gfl_h01", "gfl_values"):
        m = SSLNet(64, mode=mode)
        out = m(batch)
        assert out.shape == (4,)
        out.sum().backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.filtration.parameters())


def test_decorrelation():
    torch.manual_seed(0)
    a = torch.randn(5000, 1)
    assert decorrelation(a.repeat(1, 4)).item() > 0.99
    assert decorrelation(torch.randn(5000, 4)).item() < 0.01
