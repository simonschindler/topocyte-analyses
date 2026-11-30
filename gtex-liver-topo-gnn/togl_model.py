"""GIN backbone with an optional TOGL layer (Horn et al., ICLR 2022), reimplemented in current PyTorch Geometric.

TOGL: an MLP maps each node embedding to k vertex filtrations; dimension-0 persistence of each (togl_persistence)
gives every node a (birth, death) pair, gathered from the filtration values so gradients flow; an MLP embeds
(f, death - f) and adds it residually to the node embedding. Dimension 1 is left out (on a bare graph its classes
never die). A tiny fixed per-node offset makes the vertex order strict.

``mode``: "gin" (no extra layer), "togl" (persistence), "control" (the same layer and parameters with death := f,
i.e. zero persistence everywhere: added capacity without topology).

Domain regularisation (added 2026-11-29, Simon: "regularize TOGL to look for bigger spatially continuous domains"),
both scale-free, computed per graph and filtration and averaged; Net.reg holds them after each forward pass:
- ``tv``: total variation, mean over edges |f(u) - f(v)| divided by the mean absolute deviation of f over the graph's
  nodes. Low for piecewise-constant fields with few borders, about 1 or more for tile-level noise.
- ``topo``: share of the finite total persistence outside the TOP_M longest bars (essential classes, which die at the
  graph maximum, are left out). Low when a few long-lived components (large basins) carry the persistence.
The training loss adds lambda_tv * tv + lambda_topo * topo (togl_config.REGS). The control gets only ``tv`` (it has no
persistence).

Version 2 (regularise=2), after version 1 was gamed by near-constant maps with a few single-node pits:
- ``tv``: log(1 + mean over edges |f(u) - f(v)| / IQR of f over the graph's nodes). The interquartile range ignores a
  few extreme nodes, so a flat bulk with pits scores worst, not best; the log keeps the penalty bounded in practice.
- ``topo``: 1 - (sum of the TOP_M largest area-weighted finite persistences) / (total finite persistence), where a bar
  is weighted by min(1, basin / min_area) and basin is the number of nodes in the component it created, at its death.
  Long bars over small basins (pits) count in the total but not in the kept part.
"""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GINConv, global_max_pool, global_mean_pool

import togl_persistence as tp

OFFSET = 1e-6
TOP_M = 10
EPS = 1e-8


def tv_ratio(F, edge_index, batch):
    from torch_geometric.utils import scatter

    n_graphs = int(batch.max()) + 1
    src, dst = edge_index
    eb = batch[src]
    tv = scatter((F[src] - F[dst]).abs(), eb, 0, dim_size=n_graphs, reduce="mean")
    mean = scatter(F, batch, 0, dim_size=n_graphs, reduce="mean")
    mad = scatter((F - mean[batch]).abs(), batch, 0, dim_size=n_graphs, reduce="mean")
    return (tv / (mad + EPS)).mean()


def tv_iqr(F, edge_index, batch):
    src, dst = edge_index
    out = []
    for g in range(int(batch.max()) + 1):
        idx = (batch == g).nonzero().squeeze(1)
        Fg = F[idx]
        q = torch.quantile(Fg, torch.tensor([0.25, 0.75], device=F.device, dtype=F.dtype), dim=0)
        e = batch[src] == g
        tv = (F[src[e]] - F[dst[e]]).abs().mean(0)
        out.append(torch.log1p(tv / (q[1] - q[0] + EPS)))
    return torch.stack(out).mean()


def topo_share_area(F, death, D, basin, batch, min_area, m=TOP_M):
    pers = death - F
    w = (basin.to(F.dtype) / min_area).clamp(max=1.0)
    out = []
    for g in range(int(batch.max()) + 1):
        idx = (batch == g).nonzero().squeeze(1)
        Fg, Pg, Dg = F[idx], pers[idx], D[idx]
        top = idx[Fg.argmax(0)]
        P = torch.where(Dg == top[None, :], torch.zeros_like(Pg), Pg)
        kept = (P * w[idx]).topk(min(m, P.shape[0]), dim=0).values.sum(0)
        out.append(1 - kept / (P.sum(0) + EPS))
    return torch.stack(out).mean()


def topo_share(F, death, D, batch, m=TOP_M):
    pers = death - F
    out = []
    for g in range(int(batch.max()) + 1):
        idx = (batch == g).nonzero().squeeze(1)
        Fg, Pg, Dg = F[idx], pers[idx], D[idx]
        top = idx[Fg.argmax(0)]  # the graph's maximum vertex, per filtration
        P = torch.where(Dg == top[None, :], torch.zeros_like(Pg), Pg)  # drop essential classes
        total = P.sum(0)
        kept = P.topk(min(m, P.shape[0]), dim=0).values.sum(0)
        out.append(1 - kept / (total + EPS))
    return torch.stack(out).mean()


def mlp(a: int, b: int, c: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, c))


class TOGL(nn.Module):
    def __init__(self, hidden: int, k: int, persistence: bool, regularise: int = 0, min_area: float = 100.0) -> None:
        super().__init__()
        self.k, self.persistence, self.regularise, self.min_area = k, persistence, int(regularise), min_area
        self.reg = {}
        self.filtration = mlp(hidden, hidden, k)
        self.embed = mlp(2 * k, hidden, hidden)
        self.last_ties = 0.0

    def forward(self, h, edge_index, batch):
        F = self.filtration(h)
        n = F.shape[0]
        F = F + OFFSET * torch.arange(n, device=F.device, dtype=F.dtype)[:, None] / max(n, 1)
        if self.persistence:
            Fc = F.detach().cpu().numpy()
            D, B = tp.death_and_basins(Fc, edge_index.cpu().numpy(), batch.cpu().numpy())
            self.last_ties = tp.tie_fraction(Fc[:, 0])
            Dt = torch.as_tensor(D, device=F.device)
            death = torch.gather(F, 0, Dt)
        else:
            death = F
        if self.regularise == 1:
            self.reg = {"tv": tv_ratio(F, edge_index, batch)}
            if self.persistence:
                self.reg["topo"] = topo_share(F, death, Dt, batch)
        elif self.regularise == 2:
            self.reg = {"tv": tv_iqr(F, edge_index, batch)}
            if self.persistence:
                self.reg["topo"] = topo_share_area(F, death, Dt, torch.as_tensor(B, device=F.device), batch,
                                                   self.min_area)
        return h + self.embed(torch.cat([F, death - F], dim=1)), F


class Net(nn.Module):
    def __init__(self, n_in: int, hidden: int = 64, k: int = 8, mode: str = "gin", regularise: int = 0,
                 min_area: float = 100.0) -> None:
        super().__init__()
        self.inp = nn.Linear(n_in, hidden)
        self.convs = nn.ModuleList([GINConv(mlp(hidden, hidden, hidden)) for _ in range(3)])
        self.togl = TOGL(hidden, k, persistence=(mode == "togl"), regularise=regularise, min_area=min_area) if mode in ("togl", "control") else None
        self.head = mlp(2 * hidden, hidden, 1)

    def forward(self, data, return_filtrations: bool = False):
        h = torch.relu(self.inp(data.x))
        F = None
        for i, conv in enumerate(self.convs):
            h = torch.relu(conv(h, data.edge_index))
            if i == 0 and self.togl is not None:
                h, F = self.togl(h, data.edge_index, data.batch)
        g = torch.cat([global_mean_pool(h, data.batch), global_max_pool(h, data.batch)], dim=1)
        out = self.head(g).squeeze(-1)
        return (out, F) if return_filtrations else out
