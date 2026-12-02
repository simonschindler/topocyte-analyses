"""Slides and graphs of the study.

Benchmark slides (502): the TOGL benchmark graphs of ../gtex-liver-topo-gnn, read only ("fm": 112 µm Virchow2 tiles,
64 PCs, out/togl_fm/graphs; "comp": 100 µm grid of cell-type shares, out/togl/graphs). Dev slides (12, dev_set.csv):
built here with the same builders into out/graphs/<graph>/, stage stored as NaN. Training never reads y.

  graphs.py build fm|comp
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

import ssl_config as c
import togl_persistence as tp

BENCH = {"fm": c.TOPO / "out" / "togl_fm" / "graphs", "comp": c.TOPO / "out" / "togl" / "graphs"}


def dev_slides() -> list[str]:
    return sorted(pd.read_csv(c.TOPO / "dev_set.csv")["slide"])


def _bench_slides() -> list[str]:
    o = pd.read_csv(c.TOPO / "phase1_ordinal.csv")
    dev = set(dev_slides())
    return sorted(o.loc[o["include"] & ~o["slide"].isin(dev), "slide"])


def train_slides() -> list[str]:
    return sorted(set(_bench_slides()) | set(dev_slides()))


def graph_path(slide: str, graph: str) -> Path:
    if slide in set(dev_slides()):
        return c.OUT / "graphs" / graph / f"{slide}.npz"
    return BENCH[graph] / f"{slide}.npz"


def load_graph(slide: str, graph: str) -> Data:
    z = np.load(graph_path(slide, graph))
    n = len(z["x"])
    if "rc" in z.files:
        pos, piece = z["rc"].astype(np.int64), np.zeros(n, np.int64)
    else:
        pos, piece = z["ij"].astype(np.int64), z["tissue"].astype(np.int64)
    ei = to_undirected(torch.from_numpy(z["edge_index"]).long(), num_nodes=n)
    e8, border = tp.dual_edges(pos, piece)
    return Data(x=torch.from_numpy(z["x"]).float(), edge_index=ei, edge_index8=torch.from_numpy(e8),
                border=torch.from_numpy(border), pos=torch.from_numpy(pos), piece=torch.from_numpy(piece), slide=slide)


def build_dev(graph: str) -> None:
    dest = c.OUT / "graphs" / graph
    dest.mkdir(parents=True, exist_ok=True)
    if graph == "fm":
        import togl_fm_graphs as tfg
        tmp = c.OUT / "graphs_build_fm"
        (tmp / "graphs").mkdir(parents=True, exist_ok=True)
        tfg.OUT = tmp  # tile_graph writes to OUT/graphs; never the topo-gnn folder
        pca = np.load(c.TOPO / "out" / "togl_fm" / "pca.npz")
        for s in dev_slides():
            print(tfg.tile_graph(s, pca["mean"], pca["components"], float("nan")), flush=True)
            shutil.move(str(tmp / "graphs" / f"{s}.npz"), dest / f"{s}.npz")
        shutil.rmtree(tmp)
    else:
        import togl_graphs as tg
        rows, f, types = tg.cohort()
        for s in dev_slides():
            xy, codes = tg.read_cells(s, rows, f)
            x, ei, rc = tg.grid_graph(np.asarray(xy, float), np.asarray(codes), len(types))
            np.savez_compressed(dest / f"{s}.npz", x=x, edge_index=ei, rc=rc, y=np.float32("nan"))
            print(s, x.shape[0], ei.shape[1], flush=True)
    for s in dev_slides():
        g = load_graph(s, graph)
        print("check", graph, s, tuple(g.x.shape), int(g.edge_index.shape[1]), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build_dev(sys.argv[2])
