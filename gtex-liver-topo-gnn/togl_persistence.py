"""Dimension-0 persistence of vertex filtrations on graphs, for the TOGL layer (prompt 5.1).

Lower-star filtration: a vertex enters at its value f(v), an edge at max(f(u), f(v)). Edges are processed in order with
union-find and the elder rule: when an edge joins two components, the one created later (larger creator value) dies
at the edge's value. Every vertex v gets a pair (f(v), f(d(v))) where d(v) is the endpoint of the edge that kills the
component v created; a vertex whose component merges at once has d(v) = v (zero persistence). The creator of a
surviving (essential) component dies at its graph's maximum vertex. Returning death *vertex indices* keeps the layer
differentiable: births and deaths are gathered from f on the GPU.

Runs on CPU with Numba, for k filtrations in parallel; the graph may be a batch of disjoint graphs (``batch`` gives
each vertex's graph).
"""
from __future__ import annotations

import numba
import numpy as np


@numba.njit(cache=True)
def _find(parent: np.ndarray, x: int) -> int:
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:  # path compression
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@numba.njit(cache=True)
def _h0_one(f: np.ndarray, src: np.ndarray, dst: np.ndarray, graph_max: np.ndarray, batch: np.ndarray,
            basin: np.ndarray) -> np.ndarray:
    """Fills ``basin`` in place: for each creator vertex, the size (in vertices) of its component when it dies; 1 for
    vertices that merge at once; the component size at the end for essential classes."""
    n = f.shape[0]
    size = np.ones(n, dtype=np.int64)
    ev = np.maximum(f[src], f[dst])
    order = np.argsort(ev, kind="mergesort")
    parent = np.arange(n)
    creator = np.arange(n)  # per root: the vertex that created the component (its minimum)
    death = np.full(n, -1, dtype=np.int64)
    for i in order:
        u, v = src[i], dst[i]
        a, b = _find(parent, u), _find(parent, v)
        if a == b:
            continue
        ca, cb = creator[a], creator[b]
        killer = u if f[u] >= f[v] else v
        if f[ca] < f[cb] or (f[ca] == f[cb] and ca < cb):
            death[cb] = killer  # b's component is younger
            basin[cb] = size[b]
            parent[b] = a
            size[a] += size[b]
        else:
            death[ca] = killer
            basin[ca] = size[a]
            parent[a] = b
            size[b] += size[a]
    for v in range(n):
        if death[v] == -1:
            if _find(parent, v) == v or creator[_find(parent, v)] == v:
                death[v] = graph_max[batch[v]]  # an essential class
                basin[v] = size[_find(parent, v)]
            else:
                death[v] = v
                basin[v] = 1
    return death


@numba.njit(parallel=True, cache=True)
def _h0_many(F: np.ndarray, src: np.ndarray, dst: np.ndarray, batch: np.ndarray, n_graphs: int):
    n, k = F.shape
    out = np.empty((n, k), dtype=np.int64)
    basins = np.ones((n, k), dtype=np.int64)
    for j in numba.prange(k):
        f = F[:, j].copy()
        graph_max = np.full(n_graphs, -1, dtype=np.int64)
        for v in range(n):
            g = batch[v]
            if graph_max[g] == -1 or f[v] > f[graph_max[g]]:
                graph_max[g] = v
        b = np.ones(n, dtype=np.int64)
        out[:, j] = _h0_one(f, src, dst, graph_max, batch, b)
        basins[:, j] = b
    return out, basins


def death_vertices(F: np.ndarray, edge_index: np.ndarray, batch: np.ndarray | None = None) -> np.ndarray:
    """(n, k) int64: for each vertex and filtration, the vertex whose value is the death of the class it created."""
    return death_and_basins(F, edge_index, batch)[0]


def death_and_basins(F: np.ndarray, edge_index: np.ndarray, batch: np.ndarray | None = None):
    """death_vertices plus (n, k) basin sizes: the number of vertices in the component a vertex created, at its death."""
    F = np.ascontiguousarray(F, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
    n = F.shape[0]
    batch = np.zeros(n, dtype=np.int64) if batch is None else np.ascontiguousarray(batch, dtype=np.int64)
    src = np.ascontiguousarray(edge_index[0], dtype=np.int64)
    dst = np.ascontiguousarray(edge_index[1], dtype=np.int64)
    return _h0_many(F, src, dst, batch, int(batch.max()) + 1 if n else 1)


def dual_edges(pos: np.ndarray, piece: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """8-neighbour edges (each pair once) between nodes on an integer lattice, and the border mask: nodes with at least
    one of their 8 lattice neighbours missing (outside the tissue or a gap in it). ``piece`` separates lattices (tissue
    pieces of the Virchow2 tile graphs); nodes of different pieces are never neighbours."""
    pos = np.asarray(pos, dtype=np.int64)
    piece = np.zeros(len(pos), np.int64) if piece is None else np.asarray(piece, dtype=np.int64)
    key = {(int(p), int(a), int(b)): n for n, (p, (a, b)) in enumerate(zip(piece, pos))}
    src, dst, n_nb = [], [], np.zeros(len(pos), np.int64)
    for n, (p, (a, b)) in enumerate(zip(piece, pos)):
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                if (da or db) and (int(p), int(a) + da, int(b) + db) in key:
                    n_nb[n] += 1
                    m = key[(int(p), int(a) + da, int(b) + db)]
                    if m > n:
                        src.append(n)
                        dst.append(m)
    return np.array([src, dst], dtype=np.int64).reshape(2, -1), n_nb < 8


def h1_pairs(F: np.ndarray, edge8: np.ndarray, border: np.ndarray, batch: np.ndarray | None = None):
    """Dimension-1 persistence of the lower-star filtration on the cubical complex of the 4-neighbour lattice graph
    (vertices, 4-neighbour edges, and every 2x2 square whose four corners are nodes; a cell enters at the maximum of its
    corners). By Alexander duality an H1 class is an 8-connected region of late vertices (f > t) that touches neither
    the lattice border nor a gap: it is born when its enclosing loop closes (t = s) and dies when it fills (t = m).
    Computed as H0 of the superlevel filtration (union-find on -f over the 8-neighbour graph) with one virtual
    "outside" node that enters first and is joined to every border node. Regions joined to a gap merge with the outside
    and give no bar, so loops around holes in the tissue (which never die) are ignored by construction.

    Returns (killer, basin), each (n, k): a vertex v that is the maximum of an enclosed region has the bar
    (f(killer[v]), f(v)) of persistence f(v) - f(killer[v]) >= 0 and basin[v] vertices in the region when it fills;
    killer[v] == v means no bar at v."""
    F = np.ascontiguousarray(F, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
    n, k = F.shape
    G = np.vstack([-F, np.full((1, k), -np.inf)])
    b = np.flatnonzero(border)
    src = np.ascontiguousarray(np.concatenate([edge8[0], b]), dtype=np.int64)
    dst = np.ascontiguousarray(np.concatenate([edge8[1], np.full(len(b), n)]), dtype=np.int64)
    batch_aug = np.zeros(n + 1, dtype=np.int64)  # the duality needs no per-graph maxima: every region merges outside
    killer, basin = _h0_many(G, src, dst, batch_aug, 1)
    killer, basin = killer[:n], basin[:n]
    none = killer >= n  # cannot happen (the outside is the oldest class); guard anyway
    killer[none] = np.broadcast_to(np.arange(n)[:, None], (n, k))[none]
    return killer, basin


def tie_fraction(f: np.ndarray) -> float:
    """Share of vertices whose value another vertex shares (logged per prompt 5.1)."""
    _, counts = np.unique(f, return_counts=True)
    return float(counts[counts > 1].sum() / len(f)) if len(f) else 0.0
