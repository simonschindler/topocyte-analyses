import numpy as np
import torch
from torch_geometric.data import Batch, Data

from test_togl_persistence import grid_edges
from togl_model import Net


def graphs():
    rng = np.random.default_rng(0)
    out = []
    for h, w in ((6, 7), (5, 9)):
        out.append(Data(x=torch.tensor(rng.random((h * w, 15)), dtype=torch.float32),
                        edge_index=torch.tensor(grid_edges(h, w)), y=torch.tensor([1.0])))
    return Batch.from_data_list(out)


def test_togl_gets_gradients_through_births_and_deaths():
    torch.manual_seed(0)
    net = Net(15, hidden=16, k=4, mode="togl")
    b = graphs()
    out, F = net(b, return_filtrations=True)
    assert out.shape == (2,) and F.shape == (b.num_nodes, 4)
    out.sum().backward()
    g = net.togl.filtration[0].weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


def test_the_control_has_the_same_parameters_and_no_persistence():
    togl, ctrl = Net(15, 16, 4, "togl"), Net(15, 16, 4, "control")
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert count(togl) == count(ctrl) > count(Net(15, 16, 4, "gin"))
    ctrl.load_state_dict(togl.state_dict())
    b = graphs()
    assert not torch.allclose(togl(b), ctrl(b))


def test_domain_regularisers_prefer_large_domains_and_have_gradients():
    import togl_persistence as tp
    from togl_model import topo_share, tv_ratio

    h, w = 20, 20
    ei = torch.tensor(grid_edges(h, w))
    batch = torch.zeros(h * w, dtype=torch.long)
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:h, :w]
    two_basins = np.minimum((yy - 5) ** 2 + (xx - 5) ** 2, (yy - 14) ** 2 + (xx - 14) ** 2).astype(float)
    fields = {"domains": two_basins.ravel() + 1e-3 * rng.random(h * w), "noise": rng.random(h * w)}
    vals = {}
    for name, f in fields.items():
        F = torch.tensor(f[:, None], dtype=torch.float64, requires_grad=True)
        D = torch.as_tensor(tp.death_vertices(F.detach().numpy(), ei.numpy(), batch.numpy()))
        death = torch.gather(F, 0, D)
        tv, topo = tv_ratio(F, ei, batch), topo_share(F, death, D, batch)
        (tv + topo).backward()
        assert torch.isfinite(F.grad).all() and F.grad.abs().sum() > 0
        vals[name] = (float(tv), float(topo))
    assert vals["domains"][0] < vals["noise"][0] / 3
    assert vals["domains"][1] < vals["noise"][1] / 3


def test_regularised_net_exposes_terms():
    net = Net(15, 16, 4, "togl", regularise=True)
    net(graphs())
    assert set(net.togl.reg) == {"tv", "topo"}
    ctrl = Net(15, 16, 4, "control", regularise=True)
    ctrl(graphs())
    assert set(ctrl.togl.reg) == {"tv"}


def test_basin_sizes_match_reference():
    import togl_persistence as tp
    from togl_domain_metrics import basins

    ei = grid_edges(15, 17)
    rng = np.random.default_rng(3)
    f = rng.random(15 * 17)
    D, B = tp.death_and_basins(f[:, None], ei)
    ref = basins(f, ei)
    for v, size in ref.items():
        assert B[v, 0] == size
    assert (D[:, 0] == tp.death_vertices(f[:, None], ei)[:, 0]).all()


def test_v2_regularisers_reject_flat_maps_with_pits():
    import togl_persistence as tp
    from togl_model import topo_share_area, tv_iqr

    h, w = 20, 20
    ei = torch.tensor(grid_edges(h, w))
    batch = torch.zeros(h * w, dtype=torch.long)
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:h, :w]
    domains = np.minimum((yy - 5) ** 2 + (xx - 5) ** 2, (yy - 14) ** 2 + (xx - 14) ** 2).astype(float)
    pits = np.ones((h, w))
    pits[[3, 10, 16], [4, 12, 7]] = -5.0
    fields = {"domains": domains.ravel(), "pits": pits.ravel(), "noise": rng.random(h * w)}
    vals = {}
    for name, f in fields.items():
        f = f + 1e-4 * rng.random(h * w)
        F = torch.tensor(f[:, None], dtype=torch.float64, requires_grad=True)
        D, B = tp.death_and_basins(F.detach().numpy(), ei.numpy(), batch.numpy())
        D = torch.as_tensor(D)
        death = torch.gather(F, 0, D)
        tv = tv_iqr(F, ei, batch)
        topo = topo_share_area(F, death, D, torch.as_tensor(B), batch, min_area=20.0)
        (tv + topo).backward()
        assert torch.isfinite(F.grad).all()
        vals[name] = (float(tv), float(topo))
    assert vals["domains"][0] < vals["noise"][0] < vals["pits"][0]
    assert vals["domains"][1] < vals["noise"][1] and vals["domains"][1] < vals["pits"][1]


def test_v2_net_exposes_terms():
    net = Net(15, 16, 4, "togl", regularise=2, min_area=5.0)
    out = net(graphs())
    assert set(net.togl.reg) == {"tv", "topo"}
    (out.sum() + net.togl.reg["tv"] + net.togl.reg["topo"]).backward()
