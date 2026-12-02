"""Arrangement-destroying nulls that keep composition exactly (spec: "The null").

A null is a permutation of the tiles: the null slide has features x[perm] on the same lattice and edges. Whole patches
of tiles (b x b blocks, or lattice disks of radius r) lying entirely inside one tissue piece are permuted among
themselves across the slide, each moved patch's content rotated by a random multiple of 90 degrees; every other tile
stays (the border arrangement that remains is identical in real and null). Patch positions come from a lattice with a
random offset per draw: blocks tile it, disk centres sit on a square lattice of spacing 2r + 1 (no overlaps).

Every null returns (perm, share, seam): the share of tiles inside whole patches, and a bool mask over the given
4-neighbour edges whose endpoints lie in different patches (or one in a patch and one outside), i.e. the edges whose
two features the null can join that real tissue never joined.

Random draws, in order: the offset, the patch order, the rotations (membership() repeats the first draw only).
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import ssl_config as c
import surrogate


def _grids(pos: np.ndarray, piece: np.ndarray):
    """Per piece: (index grid with -1 where no tile)."""
    out = []
    for p in np.unique(piece):
        m = np.flatnonzero(piece == p)
        q = pos[m] - pos[m].min(0)
        g = -np.ones(q.max(0) + 1, dtype=np.int64)
        g[q[:, 0], q[:, 1]] = m
        out.append(g)
    return out


def _disk_mask(r: int) -> np.ndarray:
    d = np.arange(-r, r + 1)
    return (d[:, None] ** 2 + d[None, :] ** 2) <= r * r


def _patches(pos, piece, name: str, scale: int, rng, offset=None) -> tuple[np.ndarray, np.ndarray]:
    """(P, M): P (m, d, d) tile indices of the whole patches, M (d, d) the patch shape."""
    if name == "block":
        d, M, step = scale, np.ones((scale, scale), bool), scale
    else:
        d, M, step = 2 * scale + 1, _disk_mask(scale), 2 * scale + 1
    oy, ox = (rng.integers(0, step, 2) if offset is None else offset)
    P = []
    for g in _grids(np.asarray(pos), np.asarray(piece)):
        H, W = g.shape
        if name == "block":
            hp, wp = -(-(H + oy) // d) * d, -(-(W + ox) // d) * d
            gp = -np.ones((hp, wp), np.int64)
            gp[oy:oy + H, ox:ox + W] = g
            blocks = gp.reshape(hp // d, d, wp // d, d).transpose(0, 2, 1, 3).reshape(-1, d, d)
        else:
            r = scale
            gp = np.pad(g, r, constant_values=-1)
            win = sliding_window_view(gp, (d, d))           # window at (cy, cx) is centred on original (cy, cx)
            blocks = win[oy:H:step][:, ox:W:step].reshape(-1, d, d)
        whole = (blocks[:, M] >= 0).all(1)
        P.append(blocks[whole])
    P = np.concatenate(P) if P else np.zeros((0, d, d), np.int64)
    return P, M


def membership(pos, piece, name: str, scale: int, rng, offset=None) -> np.ndarray:
    """Patch id per tile (-1 outside whole patches), for the same rng state as the null's first draw."""
    P, M = _patches(pos, piece, name, scale, rng, offset)
    member = -np.ones(len(pos), np.int64)
    for i, p in enumerate(P):
        member[p[M]] = i
    return member


def _null(name, pos, piece, scale, rng, edges, offset=None):
    n = len(pos)
    P, M = _patches(pos, piece, name, scale, rng, offset)
    perm = np.arange(n)
    member = -np.ones(n, np.int64)
    if len(P):
        order = rng.permutation(len(P))
        k = rng.integers(0, 4, len(P))
        for kk in range(4):
            sel = np.flatnonzero(k == kk)
            if len(sel):
                src = np.rot90(P[order[sel]], kk, axes=(1, 2))
                perm[P[sel][:, M]] = src[:, M]
        for i, p in enumerate(P):
            member[p[M]] = i
    edges = np.asarray(edges)
    seam = member[edges[0]] != member[edges[1]] if edges.size else np.zeros(0, bool)
    return perm, float((member >= 0).mean()) if n else 0.0, seam


def block_permute(pos, piece, b: int, rng, edges, offset=None):
    return _null("block", pos, piece, b, rng, edges, offset)


def disk_swap(pos, piece, r: int, rng, edges, offset=None):
    return _null("disk", pos, piece, r, rng, edges, offset)


NULLS = {"block": block_permute, "disk": disk_swap}
# value-replacing nulls (surrogate.py): fn(x, pos, piece, scale, rng) -> new features, no seams; scale = iterations
SURROGATES = {"iaaft": surrogate.iaaft}
SCALES = {"block": c.BLOCK_SIZES, "disk": c.DISK_RADII, "iaaft": c.IAAFT_ITERS}


def scale_tiles(name: str, scale: int) -> int:
    """Patch size in tiles across: block side b, disk diameter 2r + 1; 0 for a surrogate (no patches)."""
    if name in SURROGATES:
        return 0
    return scale if name == "block" else 2 * scale + 1
