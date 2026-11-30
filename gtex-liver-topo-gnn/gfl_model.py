"""Slide-level prediction from learned persistence diagrams (Simon, 2026-11-30), after Graph Filtration Learning
(Hofer, Graf, Rieck, Niethammer, Kwitt; ICML 2020, arXiv:1905.10996), with several filtrations instead of one.

Unlike TOGL (togl_model.py), where persistence is fed back into node embeddings and the prediction comes from pooled
node embeddings, here the prediction is made *only* from vectorised persistence diagrams:

1. GIN layers on the (symmetrised) graph, then an MLP to K vertex filtrations, squashed to (0, 1) by a sigmoid as in GFL.
2. Dimension-0 lower-star persistence of each filtration (togl_persistence, union-find, elder rule). Each vertex v that
   creates a class gives a bar (f(v), f(d(v))); births and deaths are gathered from f, so gradients flow.
   Bars on the diagonal (vertices that merge at once) are dropped, as in a standard persistence diagram. Essential
   classes (one per connected tissue piece) are kept separately, by their birth.
3. Vectorisation by learnable rational-hat structure elements (Hofer et al., JMLR 2019, used in GFL):
       s(x) = 1 / (1 + |x - c|_1) - 1 / (1 + | |r| - |x - c|_1 |),
   M elements on the finite bars (2-d) and M_ESS on the essential births (1-d), each filtration its own elements.
   Responses are summed over the bars of a slide and divided by its number of nodes (x 100: per 100 nodes), so a
   larger tissue section does not give larger features by itself.
4. An MLP on the concatenated vector (K * (M + M_ESS)) plus log(number of nodes) (the same area input for all models)
   predicts the stage. There is no node pooling: whatever the model uses passes through the diagrams.

``mode``:
- "gfl": as above;
- "gfl_values" (the key control): every vertex gives the degenerate bar (f(v), f(v)) and the finite elements see only
  the distribution of filtration values, without connectivity; the essential part is unchanged. Same parameters.
- "gfl_h01" (2026-11-30): H0 as in "gfl" plus dimension-1 bars, M more rational hats per filtration (2-d);
- "gfl_h1": dimension-1 bars only (no H0, no essential part).

Dimension 1 (togl_persistence.h1_pairs): the lower-star filtration on the cubical complex of the lattice (2x2 squares
filled), computed by duality as superlevel H0 on the 8-neighbour graph with the lattice border and gaps as "outside".
A bar is an 8-connected region of high f enclosed by a ring of lower f (e.g. parenchyma enclosed by septa, if the model
learns low f on septa): born when the ring closes, at f(saddle), dying when the region fills, at its maximum. Loops
around gaps in the tissue never die and are ignored (Simon, 2026-11-30). Graphs need ``edge_index8`` and ``border``
(togl_train.load_graphs).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GINConv
from torch_geometric.utils import scatter

import togl_persistence as tp

OFFSET = 1e-6
M = 32
M_ESS = 8


def mlp(a: int, b: int, c: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, c))


class RationalHat(nn.Module):
    """K groups of M rational-hat structure elements on d-dimensional points; one group per filtration."""

    def __init__(self, k: int, m: int, d: int, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.c = nn.Parameter(torch.rand(k, m, d, generator=g))
        self.r = nn.Parameter(torch.full((k, m), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, K, d) points -> (N, K, M) responses."""
        dist = (x[:, :, None, :] - self.c[None]).abs().sum(-1)
        return 1 / (1 + dist) - 1 / (1 + (self.r.abs()[None] - dist).abs())


class GFLNet(nn.Module):
    def __init__(self, n_in: int, hidden: int = 64, k: int = 8, mode: str = "gfl") -> None:
        super().__init__()
        assert mode in ("gfl", "gfl_values", "gfl_h01", "gfl_h1")
        self.k, self.mode = k, mode
        self.use_h0 = mode != "gfl_h1"
        self.use_h1 = mode in ("gfl_h01", "gfl_h1")
        self.inp = nn.Linear(n_in, hidden)
        self.convs = nn.ModuleList([GINConv(mlp(hidden, hidden, hidden)) for _ in range(3)])
        self.filtration = mlp(hidden, hidden, k)
        self.groups = []  # (name, elements per filtration), in the order of the per-node responses
        if self.use_h0:
            self.hat = RationalHat(k, M, 2, seed=1)
            self.hat_ess = RationalHat(k, M_ESS, 1, seed=2)
            self.groups += [("h0", M), ("h0_ess", M_ESS)]
        if self.use_h1:
            self.hat_h1 = RationalHat(k, M, 2, seed=3)
            self.groups += [("h1", M)]
        self.head = mlp(k * sum(m for _, m in self.groups) + 1, hidden, 1)
        self.togl = None  # interface of togl_model.Net (training loop checks it)

    def filtrations(self, data) -> torch.Tensor:
        h = torch.relu(self.inp(data.x))
        for conv in self.convs:
            h = torch.relu(conv(h, data.edge_index))
        F = torch.sigmoid(self.filtration(h))
        n = F.shape[0]
        return F + OFFSET * torch.arange(n, device=F.device, dtype=F.dtype)[:, None] / max(n, 1)

    def bars(self, F, edge_index, batch):
        """Per vertex and filtration: birth, death, finite-bar mask, essential mask (all (N, K))."""
        D = tp.death_vertices(F.detach().cpu().numpy(), edge_index.cpu().numpy(), batch.cpu().numpy())
        D = torch.as_tensor(D, device=F.device)
        death = torch.gather(F, 0, D)
        n_graphs = int(batch.max()) + 1
        top = scatter(F.detach(), batch, 0, dim_size=n_graphs, reduce="max")  # graph maximum per filtration
        is_top = torch.isclose(torch.gather(F.detach(), 0, D), top[batch], rtol=0, atol=1e-12)
        self_ = D == torch.arange(F.shape[0], device=F.device)[:, None]
        essential = is_top & ~self_ & (death - F > 0)
        # An essential class dies at the graph maximum by convention; a finite class can too, rarely: such a bar is
        # treated as essential (its birth is used, its death ignored).
        finite = ~self_ & ~essential
        return F, death, finite, essential

    @staticmethod
    def bars_h1(F, edge_index8, border):
        """Per vertex and filtration: H1 birth (saddle value), death (the region's maximum, = F), bar mask, and the
        killer (saddle) vertex indices (all (N, K))."""
        killer, _ = tp.h1_pairs(F.detach().cpu().numpy(), edge_index8.cpu().numpy(), border.cpu().numpy())
        killer = torch.as_tensor(killer, device=F.device)
        birth = torch.gather(F, 0, killer)
        has = (killer != torch.arange(F.shape[0], device=F.device)[:, None]) & (F - birth > 0)
        return birth, F, has, killer

    def forward(self, data, return_filtrations: bool = False, return_parts: bool = False):
        F = self.filtrations(data)
        batch = data.batch
        n_graphs = int(batch.max()) + 1
        parts = []
        if self.use_h0:
            birth, death, finite, essential = self.bars(F, data.edge_index, batch)
            if self.mode == "gfl_values":
                death, finite = birth, torch.ones_like(finite)
            parts.append(self.hat(torch.stack([birth, death], -1)) * finite[..., None])      # (N, K, M)
            parts.append(self.hat_ess(birth[..., None]) * essential[..., None])              # (N, K, M_ESS)
        if self.use_h1:
            b1, d1, has1, _ = self.bars_h1(F, data.edge_index8, data.border)
            parts.append(self.hat_h1(torch.stack([b1, d1], -1)) * has1[..., None])           # (N, K, M)
        per_node = torch.cat(parts, -1).flatten(1)                                           # (N, K * sum(M))
        counts = scatter(torch.ones_like(batch, dtype=F.dtype), batch, 0, dim_size=n_graphs)
        z = scatter(per_node, batch, 0, dim_size=n_graphs, reduce="sum") / counts[:, None] * 100
        area = (torch.log(counts) - 9.0)[:, None]
        out = self.head(torch.cat([z, area], 1)).squeeze(-1)
        if return_parts:
            return out, F, per_node, z
        return (out, F) if return_filtrations else out


def h1_regions(F: np.ndarray, killer: np.ndarray, edge_index8: np.ndarray, value: np.ndarray, n_top: int = 30):
    """For the viewer: paint each of the n_top most persistent H1 bars per filtration onto its enclosed region (the
    8-connected component of {f > f(saddle)} that holds the region's maximum, just before the ring closes). Returns
    (pers, val), each (n, k): per node the persistence of the most persistent enclosing bar (0 if none) and that bar's
    ``value`` (e.g. its attribution); NaN-free."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n, k = F.shape
    pers_out, val_out = np.zeros((n, k)), np.zeros((n, k))
    src, dst = edge_index8
    idx = np.arange(n)
    for j in range(k):
        f, kl = F[:, j], killer[:, j]
        p = np.where(kl != idx, f - f[kl], 0.0)
        for v in [v for v in np.argsort(p)[::-1][:n_top] if p[v] > 0][::-1]:  # ascending: the largest wins
            s = f[kl[v]]
            keep = (f[src] > s) & (f[dst] > s)
            A = coo_matrix((np.ones(keep.sum()), (src[keep], dst[keep])), shape=(n, n))
            _, lab = connected_components(A, directed=False)
            reg = (lab == lab[v]) & (f > s)
            pers_out[reg, j], val_out[reg, j] = p[v], value[v, j]
    return pers_out, val_out
