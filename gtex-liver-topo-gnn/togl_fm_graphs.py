"""Tile graphs with foundation-model node features for the TOGL benchmark (variant "fm", togl_config.py).

Simon (2026-11-29): "I'd be interested what TOGL would highlight if trained on foundation model embeddings."

Nodes: the 226 px (112 µm) tiles of the histopath pipeline (tiles.gpd). Each tissue piece (tissue_id) has its own tile
lattice; edges join 4-neighbour tiles of the same piece (planar). Node features: the Virchow2 tile embedding
(virchow2_tiles.h5ad, 2560-d; the only large pathology foundation model precomputed for all 502 slides), reduced to
N_PCS principal components. The PCA is fitted once, without labels, on N_SAMPLE random tiles per slide of all 502
benchmark slides (transductive but label-free; standardisation is refitted on the training folds in togl_train.py).
Same slides and stage labels as the composition benchmark (togl_graphs.slides()).

Writes out/togl_fm/graphs/<slide>.npz (x, edge_index, ij, tissue, origin, y) and out/togl_fm/pca.npz.

  togl_fm_graphs.py [WORKERS]
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from sklearn.decomposition import PCA

import togl_graphs as tg
import vlm_fields as vf

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "togl_fm"
MODEL = "virchow2"
N_PCS = 64
N_SAMPLE = 300
SEED = 20261129


def embeddings(slide: str) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(vf.TILES / slide / f"{MODEL}_tiles.h5ad", "r") as h:
        return h["obs/tile_id"][:].astype(int), h["X"][:]


def sample(slide: str) -> np.ndarray:
    _, X = embeddings(slide)
    rng = np.random.default_rng([SEED, int.from_bytes(slide.encode(), "little") % 2**32])
    return X[rng.choice(len(X), min(N_SAMPLE, len(X)), replace=False)]


def tile_graph(slide: str, mean: np.ndarray, comps: np.ndarray, stage: float) -> str:
    ids, X = embeddings(slide)
    t = vf.tile_table(slide).set_index("tile_id").loc[ids].reset_index()
    ij = np.zeros((len(t), 2), dtype=np.int64)
    origin = {}
    for tid, g in t.groupby("tissue_id"):
        x0, y0 = g["minx"].min(), g["miny"].min()
        fi, fj = (g["miny"] - y0) / vf.TILE_PX, (g["minx"] - x0) / vf.TILE_PX
        if not (np.allclose(fi, fi.round()) and np.allclose(fj, fj.round())):
            raise ValueError(f"{slide} tissue {tid}: tiles not on one lattice")
        ij[g.index, 0], ij[g.index, 1] = fi.round().astype(int), fj.round().astype(int)
        origin[int(tid)] = (float(x0), float(y0))
    tissue = t["tissue_id"].to_numpy().astype(np.int64)
    key = {(int(p), int(a), int(b)): n for n, (p, (a, b)) in enumerate(zip(tissue, ij))}
    edges = [(n, key[(p, a + da, b + db)]) for n, (p, (a, b)) in enumerate(zip(tissue, ij))
             for da, db in ((0, 1), (1, 0)) if (p, a + da, b + db) in key]
    ei = np.array(edges, dtype=np.int64).T if edges else np.zeros((2, 0), np.int64)
    x = ((X - mean) @ comps.T).astype(np.float32)
    org = np.array([[k, *v] for k, v in sorted(origin.items())])
    np.savez_compressed(OUT / "graphs" / f"{slide}.npz", x=x, edge_index=ei, ij=ij, tissue=tissue, origin=org,
                        y=np.float32(stage))
    return f"{slide} {len(x)} {ei.shape[1]}"


def main(workers: int) -> None:
    (OUT / "graphs").mkdir(parents=True, exist_ok=True)
    s = tg.slides()
    with Pool(workers) as pool:
        S = np.concatenate(pool.map(sample, s["slide"]))
        pca = PCA(N_PCS, random_state=SEED).fit(S)
        np.savez(OUT / "pca.npz", mean=pca.mean_, components=pca.components_,
                 explained=pca.explained_variance_ratio_, n_fit=len(S))
        print(f"PCA on {len(S)} tiles: {N_PCS} PCs explain {pca.explained_variance_ratio_.sum():.3f}", flush=True)
        args = [(sl, pca.mean_, pca.components_, float(st)) for sl, st in zip(s["slide"], s["stage"])]
        for line in pool.starmap(tile_graph, args):
            print(line, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
