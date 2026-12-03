"""Add the first N_PC principal components of the Virchow2 tile embeddings (the graph node features,
out/togl_fm/graphs) as viewer layers ``fm_pc_<j>`` to an existing FM viewer folder.

    python togl_fm_pc_layers.py [togl_fm_sym|togl_fm]      (default togl_fm_sym; run by togl_fm_pc_layers.sbatch)

Each PC is drawn on the 112 µm tiles with a diverging colour map (the sign of a PC is arbitrary) and referenced to
all slides of that viewer (``fm_pc_<j>__cohort``). Rerunning replaces earlier ``fm_pc_*`` entries; the PC layers are
listed first in each slide's fields.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from togl_fm_render import FM_G, tile_raster
from togl_render import RefSets, write_layer

HERE = Path(__file__).resolve().parent
N_PC = 8


def main() -> None:
    run = sys.argv[1] if len(sys.argv) > 1 else "togl_fm_sym"
    out = HERE / "out" / run / "viewer"
    explained = np.load(FM_G / "pca.npz")["explained"]
    refs = RefSets()
    slides = sorted(p.parent.name for p in out.glob("*/fields.json"))
    for slide in slides:
        folder = out / slide
        meta = json.loads((folder / "fields.json").read_text())
        z = np.load(FM_G / "graphs" / f"{slide}.npz")
        new, layers = [], {}
        for j in range(N_PC):
            raster, origin, bin_px = tile_raster(z, z["x"][:, j])
            name, key = f"fm_pc_{j}", f"fm_pc_{j}__cohort"
            new.append(write_layer(folder, raster, name, f"Virchow2 embedding PC {j + 1} "
                                   f"({100 * explained[j]:.1f}% of variance; sign arbitrary)", "RdBu_r", key, True))
            refs.add(key, slide, z["x"][:, j])
            layers[name] = {"origin_px": origin, "bin_px": bin_px, "shape": raster.shape}
        keep = [f for f in meta["fields"] if not f["name"].startswith("fm_pc_")]
        meta["fields"] = new + keep
        meta["layers"] = {**{k: v for k, v in meta["layers"].items() if not k.startswith("fm_pc_")}, **layers}
        (folder / "fields.json").write_text(json.dumps(meta, indent=1, default=float))
    refs.write(out)
    print(f"{run}: {N_PC} PC layers on {len(slides)} slides")


if __name__ == "__main__":
    main()
