import numpy as np
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_undirected

import togl_persistence as tp
from gfl_model import GFLNet, h1_regions
from test_togl_persistence import grid_edges


def graphs(sizes=((6, 7), (5, 9))):
    rng = np.random.default_rng(0)
    out = []
    for h, w in sizes:
        ei = to_undirected(torch.tensor(grid_edges(h, w)))
        rc = np.stack(np.divmod(np.arange(h * w), w), 1)
        assert np.array_equal(rc, np.stack(np.unravel_index(np.arange(h * w), (h, w)), 1))
        e8, border = tp.dual_edges(rc)
        out.append(Data(x=torch.tensor(rng.random((h * w, 15)), dtype=torch.float32), edge_index=ei,
                        edge_index8=torch.from_numpy(e8), border=torch.from_numpy(border), y=torch.tensor([1.0])))
    return Batch.from_data_list(out)


def test_gradients_reach_the_filtration_through_the_diagram():
    torch.manual_seed(0)
    net = GFLNet(15, 16, 4, "gfl")
    out = net(graphs())
    assert out.shape == (2,)
    out.sum().backward()
    for p in (net.filtration[0].weight, net.hat.c, net.hat.r, net.hat_ess.c):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_control_has_same_parameters_and_differs():
    a, b = GFLNet(15, 16, 4, "gfl"), GFLNet(15, 16, 4, "gfl_values")
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    b.load_state_dict(a.state_dict())
    g = graphs()
    assert not torch.allclose(a(g), b(g))


def test_one_essential_class_per_connected_piece():
    net = GFLNet(15, 16, 3, "gfl")
    g = graphs(((4, 5),))
    # two pieces in one graph: drop the edges joining column 2 to column 3
    ei = g.edge_index
    col = torch.arange(20) % 5
    keep = ~(((col[ei[0]] == 2) & (col[ei[1]] == 3)) | ((col[ei[0]] == 3) & (col[ei[1]] == 2)))
    g.edge_index = ei[:, keep]
    F = net.filtrations(g)
    _, _, finite, essential = net.bars(F, g.edge_index, g.batch)
    assert (essential.sum(0) == 2).all()
    assert not (finite & essential).any()


def test_h1_modes_train_through_the_h1_diagram():
    torch.manual_seed(0)
    g = graphs(((9, 11), (8, 10)))
    for mode in ("gfl_h01", "gfl_h1"):
        net = GFLNet(15, 16, 4, mode)
        out = net(g)
        assert out.shape == (2,)
        out.sum().backward()
        assert net.hat_h1.c.grad.abs().sum() > 0 and net.filtration[0].weight.grad.abs().sum() > 0
        assert (mode == "gfl_h1") != hasattr(net, "hat")


def test_batched_h1_equals_per_graph_h1():
    torch.manual_seed(1)
    net = GFLNet(15, 16, 3, "gfl_h01")
    g = graphs(((9, 11), (8, 10)))
    F = net.filtrations(g).detach()
    b1, _, has, _ = net.bars_h1(F, g.edge_index8, g.border)
    n0 = 99
    singles = graphs(((9, 11),)), graphs(((8, 10),))
    for (lo, hi), s in zip(((0, n0), (n0, F.shape[0])), singles):
        bs, _, hs, _ = net.bars_h1(F[lo:hi], s.edge_index8, s.border)
        assert torch.equal(hs, has[lo:hi]) and torch.allclose(bs[hs], b1[lo:hi][hs])


def test_h1_regions_paint_the_enclosed_region():
    h = w = 7
    img = np.full((h, w), 0.9)
    img[1:6, 1:6] = 0.1
    img[2:5, 2:5] = 0.5
    img[3, 3] = 0.8
    f = img.reshape(-1, 1) + 1e-9 * np.arange(h * w)[:, None]
    e8, border = tp.dual_edges(np.stack(np.divmod(np.arange(h * w), w), 1))
    killer, _ = tp.h1_pairs(f, e8, border)
    pers, val = h1_regions(f, killer, e8, np.ones_like(f))
    assert (pers.reshape(h, w)[2:5, 2:5] > 0.6).all() and (pers.reshape(h, w)[1, :] == 0).all()
