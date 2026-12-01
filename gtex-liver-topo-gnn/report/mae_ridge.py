"""Recompute the two ridge baselines' out-of-fold predictions (togl_eval computes them but never saves them) into
out/mae/ridge_preds.csv: graph, model, repeat, slide, y, pred. Same splits, features and stage weights as the eval.
The composition ridge does not depend on the graph, so it is written under both graphs; the Virchow2 ridge
(slide-mean of the embedding PCs) under fm only. Needs TOGL_VARIANT=fm (set by report/mae_compute.sbatch)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
if str(STUDY) not in sys.path:
    sys.path.insert(0, str(STUDY))


def main() -> None:
    if os.environ.get("TOGL_VARIANT") != "fm":
        raise SystemExit("set TOGL_VARIANT=fm (the Virchow2 ridge reads the fm graphs)")
    import togl_config as cfg
    import togl_eval as ev
    splits = pd.read_csv(cfg.SPLITS)
    st = pd.concat(pd.read_csv(f) for f in sorted((STUDY / "out" / "phase1" / "stats").glob("stats_*.csv"))).set_index("slide")
    st = st.join(pd.read_csv(STUDY / "phase1_ordinal.csv").set_index("slide")["stage"])
    frames = []
    for r in range(cfg.REPEATS):
        comp = ev.ridge_oof(r, splits, st).rename_axis("slide").reset_index()
        for graph in ("comp", "fm"):
            frames.append(comp.assign(graph=graph, model="ridge_composition_phase1", repeat=r))
        fm = ev.ridge_fm_oof(r, splits).rename_axis("slide").reset_index()
        frames.append(fm.assign(graph="fm", model="ridge_fm_mean", repeat=r))
    out = pd.concat(frames)[["graph", "model", "repeat", "slide", "y", "pred"]]
    path = STUDY / "out" / "mae" / "ridge_preds.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"{path}: {len(out)} rows")


if __name__ == "__main__":
    main()
