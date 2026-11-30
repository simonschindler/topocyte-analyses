"""Do the domain regularisers (togl_model.py) give larger, spatially continuous filtration domains? Descriptive metrics
of the held-out filtrations exported by togl_train.py (repeat 0, each slide from the fold model that held it out), for
TOGL without and with strong regularisation, on both graph variants.

Per slide and filtration:
- ``edge_corr``: Pearson correlation of f(u) and f(v) over the graph's edges (spatial autocorrelation; 1 = smooth);
- ``tv``: total variation ratio as in the regulariser;
- ``topo``: share of finite persistence outside the 10 longest bars, as in the regulariser;
- ``n_long``: number of finite bars longer than 10% of the filtration's range on that slide (domains that stand out);
- ``area_top``: mean basin size of the 10 longest bars in mm² (100 µm bins: 0.01 mm², 112 µm tiles: 0.0125 mm²);
- ``basin_top``: mean size, in nodes, of the basins of the 10 longest finite bars (the nodes whose component, under
  the elder rule, was created by the bar's birth vertex at the moment it dies).
Writes out/togl_domain_metrics.csv (per slide) and prints medians per variant and model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import os

HERE = Path(__file__).resolve().parent
SYM = os.environ.get("TOGL_SYM", "0") == "1"  # outputs of the symmetrised-edge runs (togl_config.py); same graphs
SETS = {("comp", "togl"): ("togl", "filtrations"), ("comp", "togl_regstrong"): ("togl", "filtrations_togl_regstrong"),
        ("fm", "togl"): ("togl_fm", "filtrations"), ("fm", "togl_regstrong"): ("togl_fm", "filtrations_togl_regstrong"),
        ("comp", "togl_regv2"): ("togl", "filtrations_togl_regv2"), ("fm", "togl_regv2"): ("togl_fm", "filtrations_togl_regv2"),
        ("comp", "gfl"): ("togl", "filtrations_gfl"), ("fm", "gfl"): ("togl_fm", "filtrations_gfl")}


def find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def basins(f: np.ndarray, ei: np.ndarray) -> dict[int, int]:
    """Size of the component created by each non-root birth vertex at the time it dies (elder rule)."""
    src, dst = ei
    order = np.argsort(np.maximum(f[src], f[dst]), kind="mergesort")
    parent = np.arange(len(f))
    size = np.ones(len(f), dtype=np.int64)
    creator = np.arange(len(f))
    out = {}
    for i in order:
        a, b = find(parent, src[i]), find(parent, dst[i])
        if a == b:
            continue
        ca, cb = creator[a], creator[b]
        young, old = (b, a) if (f[ca], ca) < (f[cb], cb) else (a, b)
        out[int(creator[young])] = int(size[young])
        parent[young] = old
        size[old] += size[young]
    return out


def metrics(F: np.ndarray, P: np.ndarray, ei: np.ndarray) -> list[dict]:
    rows = []
    src, dst = ei
    for j in range(F.shape[1]):
        f, p = F[:, j].astype(float), P[:, j].astype(float)
        mad = np.abs(f - f.mean()).mean() + 1e-12
        b = basins(f, ei)
        finite = np.zeros(len(f), bool)
        finite[list(b)] = True
        pf = np.where(finite, p, 0.0)
        top = np.argsort(-pf)[:10]
        rng = f.max() - f.min() + 1e-12
        rows.append({"filtration": j + 1, "edge_corr": np.corrcoef(f[src], f[dst])[0, 1],
                     "tv": np.abs(f[src] - f[dst]).mean() / mad,
                     "topo": 1 - pf[top].sum() / (pf.sum() + 1e-12),
                     "n_long": int((pf > 0.1 * rng).sum()),
                     "basin_top": float(np.mean([b[int(v)] for v in top if finite[v]]))})
    return rows


def main() -> None:
    out = []
    for (variant, model), (folder, sub) in SETS.items():
        d = HERE / "out" / folder
        files = sorted((d.with_name(folder + "_sym" if SYM else folder) / sub).glob("*.npz"))
        for f in files:
            z = np.load(f)
            ei = np.load(d / "graphs" / f.name)["edge_index"]
            for r in metrics(z["F"], z["pers"], ei):
                r["area_top"] = r["basin_top"] * (0.01 if variant == "comp" else 0.112 ** 2)
                out.append({"variant": variant, "model": model, "slide": f.stem, "n_nodes": len(z["F"]), **r})
        print(variant, model, len(files), "slides", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(HERE / "out" / f"togl_domain_metrics{'_sym' if SYM else ''}.csv", index=False)
    print(df.groupby(["variant", "model"])[["edge_corr", "tv", "topo", "n_long", "basin_top", "area_top", "n_nodes"]]
          .median().round(3).to_string())


if __name__ == "__main__":
    main()
