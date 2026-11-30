"""Collagen-sensitive candidate fields from the precomputed vision-language tile scores (Phase 1b).

Each slide has, per model (CONCH, PLIP, OmiCLIP), the similarity of every 226 px (112 µm) tile to 150 text prompts
(``<model>_tiles_text_similarity.h5ad``, histopath pipeline). Tiles lie on one 226 px lattice per tissue piece
(``tissue_id`` in ``tiles.gpd``), each piece with its own origin, so each piece is a separate grid; its mask is
where tiles exist.

A candidate is a model with positive prompts (scar) and optionally negative prompts (parenchyma): its tile score is
mean(similarity to the positive prompts) - mean(similarity to the negative prompts). Masked Gaussian smoothing of
``sigma_tiles`` is optional.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import geopandas as gpd
import numpy as np
from scipy import ndimage

TILES = Path("/nobackup/lab_rendeiro/projects/histopath/processed/histopathology/datasets_pq_h5ad")
TILE_PX = 226.0
MODELS = ("conch", "plip", "omiclip")
SCAR = ("Hepatic fibrosis", "Portal tract fibrosis", "Fibrosis", "Dense connective tissue", "Extracellular matrix",
        "Stromal fibrosis")
PARENCHYMA = ("Epithelium", "Simple cuboidal epithelium")


@dataclass(frozen=True)
class Candidate:
    model: str
    positive: tuple[str, ...]
    negative: tuple[str, ...] = ()
    label: str = ""


CANDIDATES = {
    **{f"{m}_hepatic_fibrosis": Candidate(m, ("Hepatic fibrosis",), (), f"{m.upper()}: 'Hepatic fibrosis'")
       for m in MODELS},
    **{f"{m}_scar_ensemble": Candidate(m, SCAR, (), f"{m.upper()}: scar prompts (6), mean") for m in MODELS},
    **{f"{m}_scar_minus_epithelium": Candidate(m, SCAR, PARENCHYMA, f"{m.upper()}: scar prompts − epithelium")
       for m in MODELS},
}


@dataclass
class Piece:
    tissue_id: int
    origin_px: tuple[float, float]
    field: np.ndarray  # (rows, cols), NaN where there is no tile


def tile_table(slide: str, folder: Path = TILES):
    t = gpd.read_parquet(folder / slide / "tiles.gpd")
    b = t.geometry.bounds
    return t.assign(minx=b["minx"].to_numpy(), miny=b["miny"].to_numpy())[["tile_id", "tissue_id", "minx", "miny"]]


def tile_scores(slide: str, candidate: Candidate, folder: Path = TILES) -> dict[int, float]:
    a = ad.read_h5ad(folder / slide / f"{candidate.model}_tiles_text_similarity.h5ad")
    names = list(a.var_names)
    X = np.asarray(a.X, dtype=np.float64)
    score = X[:, [names.index(p) for p in candidate.positive]].mean(axis=1)
    if candidate.negative:
        score = score - X[:, [names.index(p) for p in candidate.negative]].mean(axis=1)
    return dict(zip(a.obs["tile_id"].astype(int), score))


def pieces(tiles, scores: dict[int, float], sigma_tiles: float = 0.0) -> list[Piece]:
    out = []
    for tissue_id, t in tiles.groupby("tissue_id"):
        x0, y0 = t["minx"].min(), t["miny"].min()
        fx, fy = (t["minx"] - x0) / TILE_PX, (t["miny"] - y0) / TILE_PX
        if not (np.allclose(fx, fx.round()) and np.allclose(fy, fy.round())):
            raise ValueError(f"tissue {tissue_id}: its tiles are not on one {TILE_PX:g} px lattice")
        ix, iy = fx.round().astype(int).to_numpy(), fy.round().astype(int).to_numpy()
        f = np.full((iy.max() + 1, ix.max() + 1), np.nan)
        f[iy, ix] = [scores.get(int(i), np.nan) for i in t["tile_id"]]
        out.append(Piece(int(tissue_id), (float(x0), float(y0)), smooth(f, sigma_tiles)))
    return out


def smooth(field: np.ndarray, sigma_tiles: float) -> np.ndarray:
    """Masked (normalised) Gaussian smoothing: NaN bins neither give nor take weight."""
    if sigma_tiles <= 0:
        return field
    inside = np.isfinite(field)
    num = ndimage.gaussian_filter(np.where(inside, field, 0.0), sigma_tiles, mode="constant", truncate=3.0)
    den = ndimage.gaussian_filter(inside.astype(float), sigma_tiles, mode="constant", truncate=3.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(inside, num / den, np.nan)


def display_raster(ps: list[Piece], sub: int = 4) -> tuple[np.ndarray, tuple[float, float], float]:
    """All pieces on one raster of TILE_PX / sub px, each tile painted at its own position (within half a raster
    bin), for the viewer: (raster, origin_px, bin_px)."""
    bin_px = TILE_PX / sub
    x0 = min(p.origin_px[0] for p in ps)
    y0 = min(p.origin_px[1] for p in ps)
    W = max(int(round((p.origin_px[0] - x0) / bin_px)) + p.field.shape[1] * sub for p in ps)
    H = max(int(round((p.origin_px[1] - y0) / bin_px)) + p.field.shape[0] * sub for p in ps)
    out = np.full((H, W), np.nan)
    for p in ps:
        ox, oy = int(round((p.origin_px[0] - x0) / bin_px)), int(round((p.origin_px[1] - y0) / bin_px))
        big = np.kron(p.field, np.ones((sub, sub)))
        region = out[oy:oy + big.shape[0], ox:ox + big.shape[1]]
        np.copyto(region, big, where=np.isfinite(big))
    return out, (x0, y0), bin_px
