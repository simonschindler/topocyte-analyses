"""Fixed example panels for the experiment reports: random, seeded, drawn once and committed before any report
figure exists. Never re-draw a panel after looking at maps; the CSVs in this folder are the panels.

    .venv/bin/python report/panel.py draw phase1|phase2 [--out PATH] [--redraw]

Phase 2 (TOGL/GFL benchmark): 3 slides per fibrosis stage in (0, 1, 2, 4), drawn from the benchmark slides of
out/togl/splits.csv. Phase 1: 10 `nodular`, all `non_nodular_fibrosis` and 10 `control` slides of phase1_groups.csv.
Each stratum is drawn with numpy.random.default_rng(SEED).choice(sorted slides, replace=False), one generator per
panel, strata in the fixed order above. Columns: slide, stage, group, order (`order` = draw position within its
stratum; the `order == 0` slide of each stratum is the per-experiment subset). Phase 2 `group` is "stage <s>";
Phase 1 `stage` comes from phase1_ordinal.csv (empty where absent).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
SPLITS = STUDY / "out" / "togl" / "splits.csv"
ORDINAL = STUDY / "phase1_ordinal.csv"
GROUPS = STUDY / "phase1_groups.csv"

SEED_PHASE1 = 20261130
SEED_PHASE2 = 20261201
PHASE2_STAGES = (0, 1, 2, 4)
PHASE2_PER_STAGE = 3
PHASE1_STRATA = (("nodular", 10), ("non_nodular_fibrosis", None), ("control", 10))  # None: all slides
COLUMNS = ["slide", "stage", "group", "order"]


def _stages():
    o = pd.read_csv(ORDINAL, usecols=["slide", "stage"])
    return o.set_index("slide").stage.astype("Int64")


def _draw_strata(strata, seed):
    """strata: [(group label, candidate slides, n or None for all)] -> panel frame (without stage)."""
    rng = np.random.default_rng(seed)
    rows = []
    for group, slides, n in strata:
        pool = np.array(sorted(slides))
        k = len(pool) if n is None else n
        if k > len(pool):
            raise ValueError(f"stratum {group!r} has {len(pool)} slides, {k} requested")
        for order, slide in enumerate(rng.choice(pool, size=k, replace=False)):
            rows.append({"slide": str(slide), "group": group, "order": order})
    return pd.DataFrame(rows)


def draw(which):
    stages = _stages()
    if which == "phase2":
        slides = pd.Series(pd.read_csv(SPLITS).slide.unique())
        st = stages.reindex(slides).to_numpy()
        strata = [(f"stage {s}", slides[st == s].tolist(), PHASE2_PER_STAGE) for s in PHASE2_STAGES]
        p = _draw_strata(strata, SEED_PHASE2)
    elif which == "phase1":
        g = pd.read_csv(GROUPS, usecols=["slide", "group"])
        strata = [(name, g.slide[g.group == name].tolist(), n) for name, n in PHASE1_STRATA]
        p = _draw_strata(strata, SEED_PHASE1)
    else:
        raise ValueError(f"unknown panel {which!r}")
    p["stage"] = stages.reindex(p.slide).to_numpy()
    p["stage"] = p.stage.astype("Int64")
    return p[COLUMNS]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("which", choices=["phase1", "phase2"])
    d.add_argument("--out", type=Path, default=None, help="default: report/panel_<which>.csv")
    d.add_argument("--redraw", action="store_true", help="overwrite an existing panel CSV")
    a = ap.parse_args(argv)
    out = a.out or HERE / f"panel_{a.which}.csv"
    if out.exists() and not a.redraw:
        raise FileExistsError(f"{out} exists; panels are fixed. Pass --redraw only if the panel definition changed.")
    p = draw(a.which)
    p.to_csv(out, index=False)
    print(f"wrote {out} ({len(p)} slides)")
    return p


if __name__ == "__main__":
    try:
        main()
    except FileExistsError as e:
        sys.exit(str(e))
