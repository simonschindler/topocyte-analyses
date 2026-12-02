"""Null-validity gate (spec: "Null-validity gate, fixed before training").

For each graph x null x scale: per slide, one real row and one null row of non-topological statistics; a logistic
regression (5-fold, grouped by slide) separates them. A null passes when its out-of-fold AUROC <= GATE_AUROC. The real
row's seam contrast is measured on the seam edges of a second, unapplied draw of the same null, so real and null are
measured on comparable edge sets. Slides whose permuted share is below MIN_PERMUTED are skipped for that scale.

  gate.py run       -> out/gate/gate.csv, out/gate/rows/*.csv
  gate.py select    -> out/gate/selected.json  (per graph: the smallest passing patch size, ties by lower AUROC)
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import graphs
import nulls
import ssl_config as c

GATE = c.OUT / "gate"


def smooth_stats(x: np.ndarray, edges: np.ndarray, seam: np.ndarray) -> np.ndarray:
    """[mean neighbour distance, Moran's I per channel..., seam contrast, channel means..., channel variances...]."""
    x = np.asarray(x, dtype=np.float64)
    a, b = np.asarray(edges)
    d = np.linalg.norm(x[a] - x[b], axis=1)
    z = x - x.mean(0)
    den = (z ** 2).sum(0)
    moran = np.where(den > 0, len(x) / max(len(a), 1) * (z[a] * z[b]).sum(0) / np.where(den > 0, den, 1), 0.0)
    seam = np.asarray(seam, bool)
    contrast = d[seam].mean() - d[~seam].mean() if seam.any() and (~seam).any() else 0.0
    return np.concatenate([[d.mean()], moran, [contrast], x.mean(0), x.var(0)])


def _rows(g, fn, scale, rng) -> list[dict] | None:
    x, e = g.x.numpy(), g.edge_index.numpy()
    pos, piece = g.pos.numpy(), g.piece.numpy()
    perm, share, seam_null = fn(pos, piece, scale, rng, e)
    _, _, seam_real = fn(pos, piece, scale, rng, e)          # unapplied draw: the real slide's seam edges
    if share < c.MIN_PERMUTED:
        return None
    out = []
    for label, xx, seam in ((1, x, seam_real), (0, x[perm], seam_null)):
        s = smooth_stats(xx, e, seam)
        out.append({"slide": g.slide, "label": label, "share": share, **{f"s_{i}": v for i, v in enumerate(s)}})
    return out


def gate_rows(graph: str, null, scale: int, seed: int, data=None) -> pd.DataFrame:
    """Rows for one null (name in nulls.NULLS, or a callable with the null signature) and scale."""
    fn = nulls.NULLS[null] if isinstance(null, str) else null
    data = [graphs.load_graph(s, graph) for s in graphs.train_slides()] if data is None else data
    rows, skipped = [], 0
    for i, g in enumerate(data):
        r = _rows(g, fn, scale, np.random.default_rng([seed, i]))
        if r is None:
            skipped += 1
        else:
            rows += r
    df = pd.DataFrame(rows)
    df.attrs["skipped"] = skipped
    return df


def gate_auroc(df: pd.DataFrame) -> float:
    cols = [k for k in df.columns if k.startswith("s_")]
    X, y, groups = df[cols].to_numpy(), df["label"].to_numpy(), df["slide"].to_numpy()
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))


def select(gate: pd.DataFrame) -> dict:
    out = {}
    for graph, g in gate.groupby("graph", sort=True):
        ok = g[g["auroc"] <= c.GATE_AUROC].copy()
        if ok.empty:
            out[graph] = None
            continue
        ok["tiles"] = [nulls.scale_tiles(n, int(s)) for n, s in zip(ok["null"], ok["scale"])]
        best = ok.sort_values(["tiles", "auroc"]).iloc[0]
        out[graph] = {"graph": graph, "null": best["null"], "scale": int(best["scale"]), "auroc": float(best["auroc"])}
    return out


def _one(args):
    graph, slide = args
    return graphs.load_graph(slide, graph)


def run() -> None:
    (GATE / "rows").mkdir(parents=True, exist_ok=True)
    summary = []
    for graph in ("fm", "comp"):
        with Pool(8) as pool:
            data = pool.map(_one, [(graph, s) for s in graphs.train_slides()])
        for null in nulls.NULLS:
            for scale in nulls.SCALES[null]:
                df = gate_rows(graph, null, scale, c.FIT_SEED, data=data)
                df.to_csv(GATE / "rows" / f"{graph}_{null}_{scale}.csv", index=False)
                auc = gate_auroc(df) if len(df) else float("nan")
                summary.append(dict(graph=graph, null=null, scale=scale, scale_tiles=nulls.scale_tiles(null, scale),
                                    auroc=auc, median_share=float(df["share"].median()) if len(df) else float("nan"),
                                    n_slides=int(len(df) // 2), n_skipped=int(df.attrs["skipped"])))
                print(summary[-1], flush=True)
    pd.DataFrame(summary).to_csv(GATE / "gate.csv", index=False)


def main() -> None:
    if sys.argv[1] == "run":
        run()
    sel = select(pd.read_csv(GATE / "gate.csv").dropna(subset=["auroc"]))
    (GATE / "selected.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
