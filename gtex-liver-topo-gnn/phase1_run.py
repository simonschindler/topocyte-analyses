"""Phase 1 per-slide computation, as Slurm array tasks.

  phase1_run.py threshold          the fixed-threshold morphometry baseline's threshold, from the dev controls only
  phase1_run.py stats  TASK NTASK  per-slide statistics and baselines of every slide with cells outside the dev set
  phase1_run.py nulls  TASK NTASK  label-shuffle and phase-randomised nulls of the slides in phase1_groups.csv

Outputs under out/phase1/ (gitignored; per-slide tables stay on the cluster). Settings: phase1_config.py.
"""
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import persistence_compare as pc
import phase1_config as cfg
import phase1_stats as ps
import scar_fields as sf
from run_scar_fields import LIVER, read_cells

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "phase1"
N_NULL = 100
THRESHOLD_FILE = OUT / "morphometry_threshold.json"


def cohort():
    rows = pd.read_csv(LIVER / "slides.csv").set_index("Tissue Sample ID")
    f = h5py.File(LIVER / "gtex_liver_cells.h5ad", "r")
    types = [t.decode() if isinstance(t, bytes) else t for t in f["obs/cell_type/categories"][:]]
    return rows, f, types


def primary(xy, types, codes, sigma_um=cfg.SIGMA_UM, bin_um=cfg.BIN_UM):
    out = sf.compute(xy, types, codes, sigma_um=sigma_um, bin_um=bin_um, k=cfg.K)
    return out, (bin_um / 1000) ** 2


def neighbour_features(xy, codes, n_types, k=cfg.K):
    """Slide means of the viewer's per-cell neighbourhood features (k nearest others, by type): local entropy,
    KL divergence of the neighbours' composition from the slide's, homotypic excess over the slide share."""
    idx = cKDTree(xy).query(xy, k=k + 1, workers=4)[1][:, 1:]
    lab = codes[idx]
    counts = np.zeros((len(xy), n_types))
    np.add.at(counts, (np.repeat(np.arange(len(xy)), k), lab.ravel()), 1.0)
    p = counts / k
    shares = np.bincount(codes, minlength=n_types) / len(codes)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
        kl = np.nansum(np.where(p > 0, p * np.log(p / np.where(shares > 0, shares, 1.0)), 0.0), axis=1)
    homotypic = p[np.arange(len(xy)), codes] - shares[codes]
    return {"nb_entropy": float(ent.mean()), "nb_kl": float(kl.mean()), "nb_homotypic_excess": float(homotypic.mean())}


def run_threshold():
    dev = pd.read_csv(HERE / "dev_set.csv")
    rows, f, types = cohort()
    values = []
    for slide in dev.loc[dev["group"] == "control", "slide"]:
        xy, codes = read_cells(slide, rows, f)
        out, _ = primary(np.asarray(xy, float), types, codes)
        v = out["fields"][cfg.PRIMARY_FIELD]
        values.append(v[np.isfinite(v)])
    t = float(np.percentile(np.concatenate(values), 75))
    OUT.mkdir(parents=True, exist_ok=True)
    THRESHOLD_FILE.write_text(json.dumps({"threshold": t, "rule": "75th percentile of the primary field pooled over "
                                          "the 6 dev controls", "sigma_um": cfg.SIGMA_UM}, indent=1))
    print("morphometry threshold", t)


def h1_total(field, grid, area):
    h1 = pc.grid_h1(field, grid)
    return float(h1.loc[~h1["capped"], "persistence"].sum() / area), h1


def slide_stats(slide, xy, codes, types, threshold):
    xy = np.asarray(xy, dtype=np.float64)
    out, bin_mm2 = primary(xy, types, codes)
    area = out["tissue_mm2"]
    field = out["fields"][cfg.PRIMARY_FIELD]
    h1 = ps.enclosed_regions(field, pc.grid_h1(field, out["grid"]), bin_mm2)
    h1.to_csv(OUT / "classes" / f"{slide}.csv.gz", index=False)
    names = np.asarray(types)
    big = h1[~h1["capped"] & (h1["persistence"] >= cfg.SECONDARY_TAU)]
    row = {
        "slide": slide, "n_cells": len(xy), "tissue_mm2": area, "n_pieces": out["n_pieces"],
        "primary": ps.total_persistence(h1, area),
        "primary_no_boundary": ps.total_persistence(h1, area, drop_touching=True),
        "secondary_n_ge_tau": len(big) / area,
        "secondary_n_ge_tau_no_boundary": int((~big["touches_boundary"]).sum()) / area,
        "median_enclosed_mm2_ge_tau": float(big["enclosed_mm2"].median()) if len(big) else np.nan,
        "n_capped": int(h1["capped"].sum()),
        "h0_sublevel_dual": ps.h0_sublevel_total(field) / area,
        "density_field_h1": h1_total(out["fields"][cfg.NEGATIVE_CONTROL_FIELD], out["grid"], area)[0],
        **{f"{name}_h1": h1_total(out["fields"][name], out["grid"], area)[0] for name in cfg.SECONDARY_FIELDS},
        # baselines (prompt 4.4)
        "share_stromal": out["shares"]["stromal"], "share_immune": out["shares"]["immune"],
        "share_stromal_immune": out["shares"]["stromal"] + out["shares"]["immune"],
        "cell_density_per_mm2": len(xy) / area,
        "morans_i": ps.morans_i(field),
        **ps.islands(field, threshold, bin_mm2),
        **{f"comp_{t}": float(np.mean(codes == i)) for i, t in enumerate(names)},
        **neighbour_features(xy, codes, len(types)),
    }
    for sigma in cfg.SENSITIVITY_SIGMA_UM:  # test 7
        o, b = primary(xy, types, codes, sigma_um=sigma)
        h = pc.grid_h1(o["fields"][cfg.PRIMARY_FIELD], o["grid"])
        row[f"primary_sigma{sigma:g}"] = float(h.loc[~h["capped"], "persistence"].sum() / o["tissue_mm2"])
        row[f"secondary_sigma{sigma:g}"] = int((~h["capped"] & (h["persistence"] >= cfg.SECONDARY_TAU)).sum()) / o["tissue_mm2"]
        row[f"islands_sigma{sigma:g}"] = ps.islands(o["fields"][cfg.PRIMARY_FIELD], threshold, b)["n_islands"] / o["tissue_mm2"]
    for bin_um in cfg.SENSITIVITY_BIN_UM:
        o, b = primary(xy, types, codes, bin_um=bin_um)
        h = pc.grid_h1(o["fields"][cfg.PRIMARY_FIELD], o["grid"])
        row[f"primary_bin{bin_um:g}"] = float(h.loc[~h["capped"], "persistence"].sum() / o["tissue_mm2"])
        row[f"secondary_bin{bin_um:g}"] = int((~h["capped"] & (h["persistence"] >= cfg.SECONDARY_TAU)).sum()) / o["tissue_mm2"]
        row[f"islands_bin{bin_um:g}"] = ps.islands(o["fields"][cfg.PRIMARY_FIELD], threshold, b)["n_islands"] / o["tissue_mm2"]
    return row


def slide_nulls(xy, codes, types, seed):
    xy = np.asarray(xy, dtype=np.float64)
    out, _ = primary(xy, types, codes)
    grid, mask, area = out["grid"], out["mask"], out["tissue_mm2"]
    field = out["fields"][cfg.PRIMARY_FIELD]
    flag = np.isin(np.asarray(types), sf.STROMAL + sf.IMMUNE)[codes]
    rng = np.random.default_rng(seed)

    def stats(f):
        h = pc.grid_h1(f, grid)
        fin = h[~h["capped"]]
        return fin["persistence"].sum() / area, int((fin["persistence"] >= cfg.SECONDARY_TAU).sum()) / area

    observed = stats(field)
    shuffle = [stats(sf.fraction_field(xy, rng.permutation(flag), grid, mask, cfg.SIGMA_UM, cfg.BIN_UM))
               for _ in range(N_NULL)]
    phase = [stats(ps.phase_surrogate(field, rng)) for _ in range(N_NULL)]
    iaaft = [stats(ps.iaaft_surrogate(field, rng)) for _ in range(N_NULL)]
    return observed, np.array(shuffle), np.array(phase), np.array(iaaft)


def chunk(items, task, ntask):
    return [x for i, x in enumerate(items) if i % ntask == task]


def main(argv):
    mode = argv[0]
    if mode == "threshold":
        return run_threshold()
    task, ntask = int(argv[1]), int(argv[2])
    rows, f, types = cohort()
    dev = set(pd.read_csv(HERE / "dev_set.csv")["slide"])
    t0 = time.time()
    if mode == "stats":
        threshold = json.loads(THRESHOLD_FILE.read_text())["threshold"]
        (OUT / "classes").mkdir(parents=True, exist_ok=True)
        (OUT / "stats").mkdir(parents=True, exist_ok=True)
        with_cells = pd.read_csv(HERE / "recon" / "out" / "cells_per_slide.csv", usecols=["slide"])["slide"]
        slides = chunk(sorted(s for s in with_cells if s not in dev), task, ntask)
        out = []
        for slide in slides:
            xy, codes = read_cells(slide, rows, f)
            out.append(slide_stats(slide, xy, codes, types, threshold))
            print(f"{slide} {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(out).to_csv(OUT / "stats" / f"stats_{task:03d}.csv", index=False)
    elif mode == "nulls":
        (OUT / "nulls").mkdir(parents=True, exist_ok=True)
        groups = pd.read_csv(HERE / "phase1_groups.csv")
        slides = chunk(sorted(groups["slide"]), task, ntask)
        for slide in slides:
            xy, codes = read_cells(slide, rows, f)
            seed = cfg.SEED + int.from_bytes(slide.encode()[-8:], "little") % 1_000_000
            observed, shuffle, phase, iaaft = slide_nulls(xy, codes, types, seed)
            np.savez(OUT / "nulls" / f"{slide}.npz", observed=observed, shuffle=shuffle, phase=phase, iaaft=iaaft)
            print(f"{slide} {time.time() - t0:.0f}s", flush=True)
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main(sys.argv[1:])
