"""Recompute Phase 1's duality check (H0 sublevel total) with the fixed h0_sublevel_total for every non-dev slide;
nothing else of Phase 1 changes. Writes out/phase1/dual_recheck.csv. Usage: phase1_dual_recheck.py TASK NTASK."""
import sys

import numpy as np
import pandas as pd

import phase1_config as cfg
import phase1_stats as ps
import scar_fields as sf
from phase1_run import HERE, OUT, chunk, cohort
from run_scar_fields import read_cells

task, ntask = int(sys.argv[1]), int(sys.argv[2])
rows, f, types = cohort()
dev = set(pd.read_csv(HERE / "dev_set.csv")["slide"])
with_cells = pd.read_csv(HERE / "recon" / "out" / "cells_per_slide.csv", usecols=["slide"])["slide"]
out = []
for slide in chunk(sorted(s for s in with_cells if s not in dev), task, ntask):
    xy, codes = read_cells(slide, rows, f)
    o = sf.compute(np.asarray(xy, float), types, codes, sigma_um=cfg.SIGMA_UM)
    out.append({"slide": slide, "h0_sublevel_dual_fixed": ps.h0_sublevel_total(o["fields"][cfg.PRIMARY_FIELD]) / o["tissue_mm2"]})
(OUT / "dual").mkdir(exist_ok=True)
pd.DataFrame(out).to_csv(OUT / "dual" / f"dual_{task:03d}.csv", index=False)
