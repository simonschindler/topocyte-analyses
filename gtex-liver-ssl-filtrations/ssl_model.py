"""GFL for the self-supervised objective: K learned vertex filtrations -> H0 (+ essential) and H1 diagrams ->
rational-hat vectorisation -> one logit, real (1) vs null (0). The machinery is gfl_model.GFLNet of
../gtex-liver-topo-gnn, unchanged except for the number of message-passing layers:

- gin_layers = 0 ("pointwise"): f = MLP of each tile's own features. A real slide and its null then have the same
  multiset of filtration values (up to GFLNet's 1e-6 index tie-break), so any separation is topological.
- gin_layers = 1: one GIN layer on the 4-neighbour lattice (Simon, 2026-12-02: three layers smooth over too many tiles).

mode "gfl_h01": H0 and H1 bars; "gfl_values": GFLNet's values control (degenerate H0 bars (f, f), no H1).
"""
from __future__ import annotations

import torch
from torch import nn

import ssl_config as c
from gfl_model import GFLNet


class SSLNet(GFLNet):
    def __init__(self, n_in: int, k: int = c.K, hidden: int = c.HIDDEN, gin_layers: int = 0,
                 mode: str = "gfl_h01") -> None:
        assert mode in ("gfl_h01", "gfl_values") and gin_layers in (0, 1)
        super().__init__(n_in, hidden=hidden, k=k, mode=mode)
        self.convs = nn.ModuleList(list(self.convs)[:gin_layers])
        self.gin_layers = gin_layers


def decorrelation(F: torch.Tensor) -> torch.Tensor:
    """Mean squared off-diagonal correlation between the columns of F (tiles x filtrations)."""
    Z = (F - F.mean(0)) / (F.std(0) + 1e-8)
    C = Z.T @ Z / (F.shape[0] - 1)
    k = F.shape[1]
    return ((C ** 2).sum() - (torch.diagonal(C) ** 2).sum()) / (k * (k - 1))
