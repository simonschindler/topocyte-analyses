"""Alpha persistent homology (H0, H1) of every non-dev slide's cells, for the Betti-curve fPCA baseline (prompt 4.4).

The earlier studies' slice 0 (gtex-liver-pathology-slices): tc.ph.compute_persistent_homology(cells in level-0 px,
filtration="alpha", max_dim=1). The fPCA itself is fitted later, inside each cross-validation fold on the training
slides only (phase1_tests.py), so no basis sees a test slide. Writes out/phase1/alpha/<slide>.npz (h0, h1 diagrams).
Run with PYTHONPATH at the topocyte checkout; its commit is written to out/phase1/alpha/topocyte_commit.txt.

  phase1_alpha.py TASK NTASK
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import topocyte as tc

from phase1_run import HERE, OUT, chunk, cohort
from run_scar_fields import read_cells

TOPOCYTE_COMMIT = "18e3aa5"


def main(task: int, ntask: int) -> None:
    folder = OUT / "alpha"
    folder.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(Path(tc.__file__).parents[1]), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    if commit != TOPOCYTE_COMMIT:
        raise SystemExit(f"topocyte at {commit}, not the pinned {TOPOCYTE_COMMIT}")
    (folder / "topocyte_commit.txt").write_text(commit + "\n")
    rows, f, _ = cohort()
    dev = set(pd.read_csv(HERE / "dev_set.csv")["slide"])
    with_cells = pd.read_csv(HERE / "recon" / "out" / "cells_per_slide.csv", usecols=["slide"])["slide"]
    t0 = time.time()
    for slide in chunk(sorted(s for s in with_cells if s not in dev), task, ntask):
        if (folder / f"{slide}.npz").exists():
            continue
        xy, _ = read_cells(slide, rows, f)
        r = tc.ph.compute_persistent_homology(np.asarray(xy, dtype=np.float64), filtration="alpha", max_dim=1)
        np.savez(folder / f"{slide}.npz", h0=r.diagrams[0], h1=r.diagrams[1])
        print(f"{slide} {len(xy):,} cells {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
