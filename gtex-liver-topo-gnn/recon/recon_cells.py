"""Phase 0 reconnaissance: cells, tissue area and HistoPLUS type counts per slide; graph file contents."""
import csv, json, os, sys, time
from pathlib import Path
import h5py, numpy as np, pandas as pd, geopandas as gpd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
LIVER = Path("/nobackup/lab_rendeiro/projects/topocyte/topocyte_data/gtex_tissues/liver")
TILES = Path("/nobackup/lab_rendeiro/projects/histopath/processed/histopathology/datasets_pq_h5ad")
GNN = Path("/nobackup/lab_rendeiro/projects/GNN-for-tissue-clocks/data")
UM = 0.4942
t0 = time.time()
cohort = pd.read_csv(HERE.parent / "liver_cohort_review.csv", dtype=str, keep_default_na=False)
slides = pd.read_csv(LIVER / "slides.csv")
with h5py.File(LIVER / "gtex_liver_cells.h5ad", "r") as f:
    types = [t.decode() if isinstance(t, bytes) else t for t in f["obs/cell_type/categories"][:]]
    codes = f["obs/cell_type/codes"][:]
    xy = f["obsm/spatial"][:]
print("read", time.time() - t0, flush=True)
rows = []
for r in slides.itertuples(index=False):
    s, e = r.row_start, r.row_end
    c = np.bincount(codes[s:e], minlength=len(types))
    p = xy[s:e] * UM
    occ = {b: len(np.unique(np.floor(p / b).astype(np.int64) @ np.array([1, 1 << 32]))) for b in (50, 100)}
    rows.append({"slide": r._0, "n_cells": e - s, "area_mm2_bins50": occ[50] * 0.05**2,
                 "area_mm2_bins100": occ[100] * 0.1**2, **{t: int(x) for t, x in zip(types, c)}})
df = pd.DataFrame(rows)
# tissue area from the histopath tissue polygons
areas = {}
for sid in cohort["Tissue Sample ID"]:
    p = TILES / sid / "tissues.gpd"
    if p.exists():
        g = gpd.read_parquet(p)
        areas[sid] = (g.geometry.area.sum() * (UM / 1000) ** 2, len(g))
df["tissue_mm2_polygons"] = df["slide"].map(lambda s: areas.get(s, (np.nan, 0))[0])
df["n_tissue_pieces_polygons"] = df["slide"].map(lambda s: areas.get(s, (np.nan, 0))[1])
df.to_csv(OUT / "cells_per_slide.csv", index=False)
print("cells done", time.time() - t0, flush=True)
# tile geometry of one slide
g = gpd.read_parquet(TILES / "GTEX-13NYS-1226" / "tiles.gpd")
info = {"tiles_columns": list(g.columns), "n_tiles": len(g), "tile_bounds_first": list(g.geometry.iloc[0].bounds)}
import anndata as ad
for name in ("virchow2_tiles.h5ad", "conch_tiles.h5ad", "h0-mini_tiles.h5ad", "plip_tiles.h5ad", "omiclip_tiles.h5ad"):
    a = ad.read_h5ad(TILES / "GTEX-13NYS-1226" / name, backed="r")
    info[name] = {"shape": list(a.shape), "obs": list(a.obs.columns), "uns": list(a.uns.keys()), "obsp": list(a.obsp.keys())}
import torch
for f in (GNN / "py_graph_64/GTEX-13NYS-1226.uni.pt", GNN / "processed/mesh_graphs_virchow2/GTEX-13NYS-1226_virchow2.pt",
          GNN / "processed/mesh_graphs_virchow2_1280/GTEX-13NYS-1226_virchow2_1280.pt"):
    try:
        d = torch.load(f, weights_only=False)
        d = d if isinstance(d, dict) else {k: d[k] for k in d.keys()}
        info[f.name] = {k: (list(v.shape) if hasattr(v, "shape") else str(v)[:80]) for k, v in d.items()}
    except Exception as e:
        info[f.name] = f"ERR {type(e).__name__}: {e}"
(OUT / "tile_and_graph_info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1)[:3000])
print("done", time.time() - t0)
