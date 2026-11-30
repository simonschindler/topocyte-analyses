"""Phase 1 display layers, recomputed for the viewer: the primary field and the regions its H1 classes enclose.

Display only. Phase 1 (phase1_run.py stats) saved per slide the H1 classes (out/phase1/classes/<slide>.csv.gz) but
not the field or the regions. This recomputes them with the frozen settings (phase1_config.py, phase1_run.primary)
for the slides that have stored classes; Phase 1 statistics, classes and results are never recomputed or written.

  phase1_display.py run TASK NTASK   per slide (chunked as phase1_run.chunk): out/phase1/viewer/<slide>/ with
                                     fields.json and two value-encoded layers (field_layers.py, "u16rg"):
                                     - stromal_immune_frac: the Phase 1 field (50 µm bins, σ 100 µm), NaN outside;
                                     - h1_region_pers: per bin, the persistence of the most persistent finite (not
                                       capped) H1 class whose enclosed region holds the bin, NaN in no region. A
                                       class's region is phase1_stats.enclosed_regions's: the 4-connected component
                                       of {field < birth} holding the death bin.
                                     and out/phase1/display_check/check_<task>.csv, recomputed classes vs stored.
  phase1_display.py refs             after all tasks: the cohort references out/phase1/viewer/ref/<key>.json (from
                                     the written layers), out/phase1/display_check.csv (the task CSVs merged) and
                                     out/phase1/viewer_slides.csv (slide, group) for serve.py --slides.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

import field_layers as fl
import persistence_compare as pc
import phase1_config as cfg
import phase1_run as pr
from run_scar_fields import read_cells

HERE = Path(__file__).resolve().parent
OUT = pr.OUT  # out/phase1
VIEWER = OUT / "viewer"
CHECK_DIR = OUT / "display_check"
CLASSES = OUT / "classes"
FIELD = cfg.PRIMARY_FIELD  # stromal_immune_frac
REGION = "h1_region_pers"
LAYERS = {
    FIELD: ("Stromal + immune fraction (Phase 1 field: 50 µm bins, σ 100 µm)", "magma"),
    REGION: ("Persistence of the most persistent finite H1 class enclosing the bin", "viridis"),
}


def ref_key(name: str) -> str:
    return f"{name}__cohort"


def region_persistence(field: np.ndarray, h1: pd.DataFrame) -> np.ndarray:
    """Per bin, the largest persistence of the finite H1 classes whose enclosed region holds it; NaN elsewhere."""
    out = np.full(field.shape, np.nan)
    filled = np.where(np.isfinite(field), field, np.inf)
    fin = h1[~h1["capped"].astype(bool)]
    for birth, idx in fin.groupby("birth").groups.items():
        lab = ndimage.label(filled < birth)[0]
        best = {}
        for i in idx:
            k = lab[int(fin.at[i, "row"]), int(fin.at[i, "col"])]
            if k:
                best[k] = max(best.get(k, -np.inf), float(fin.at[i, "persistence"]))
        for k, p in best.items():
            region = lab == k
            out[region] = np.fmax(out[region], p)
    return out


def compare_classes(stored: pd.DataFrame, recomputed: pd.DataFrame) -> tuple[int, int, float]:
    """(n stored, n recomputed, max |Δ persistence|) of the classes matched by (row, col, birth) after sorting; the
    difference is NaN if the counts or the matched keys (row, col, birth) differ. Birth and persistence are compared at
    float32, the precision
    Phase 1 computed and stored it in (the field is float32; the CSV holds each value's shortest float32 repr, which
    read back as float64 is off by up to half a float32 step, ~1e-9 at these magnitudes)."""
    key = ["row", "col", "birth"]
    a = stored.sort_values(key).reset_index(drop=True)
    b = recomputed.sort_values(key).reset_index(drop=True)
    if len(a) != len(b):
        return len(a), len(b), float("nan")
    if len(a) == 0:
        return 0, 0, 0.0
    if not (np.array_equal(a["row"].to_numpy(), b["row"].to_numpy())
            and np.array_equal(a["col"].to_numpy(), b["col"].to_numpy())
            and np.array_equal(a["birth"].to_numpy(np.float32), b["birth"].to_numpy(np.float32))):
        return len(a), len(b), float("nan")
    pa, pb = (x["persistence"].to_numpy(np.float32).astype(np.float64) for x in (a, b))
    diff = np.abs(pa - pb)
    return len(a), len(b), float(diff.max())


def write_slide(folder: Path, slide: str, field: np.ndarray, h1: pd.DataFrame, grid, params: dict) -> dict:
    """The two layers and fields.json of one slide under <folder>/<slide>/; returns the fields.json content."""
    d = Path(folder) / slide
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, values in ((FIELD, field), (REGION, region_persistence(field, h1))):
        png, lo, hi = fl.encode(values)
        (d / f"{name}.png").write_bytes(png)
        label, cmap = LAYERS[name]
        entries.append(fl.layer_entry(name, label, cmap, lo, hi, ref_key(name)))
    meta = {"slide": slide, "origin_px": list(grid.origin_px), "bin_px": grid.bin_px, "shape": list(grid.shape),
            "params": params, "fields": entries}
    (d / "fields.json").write_text(json.dumps(meta, indent=1))
    return meta


def display_slide(slide: str, rows: pd.DataFrame, f, types: list[str], folder: Path = VIEWER) -> dict:
    """Recompute one slide's field and classes, write its layers, and check the classes against the stored ones."""
    xy, codes = read_cells(slide, rows, f)
    out, _ = pr.primary(np.asarray(xy, dtype=np.float64), types, codes)
    field = out["fields"][FIELD]
    h1 = pc.grid_h1(field, out["grid"])
    write_slide(folder, slide, field, h1, out["grid"], out["params"])
    stored = pd.read_csv(CLASSES / f"{slide}.csv.gz")
    n_s, n_r, d = compare_classes(stored, h1)
    return {"slide": slide, "n_classes_stored": n_s, "n_classes_recomputed": n_r, "max_abs_persistence_diff": d}


def slides() -> list[str]:
    return sorted(p.name[: -len(".csv.gz")] for p in CLASSES.glob("*.csv.gz"))


def write_refs(folder: Path, names: list[str]) -> int:
    """Cohort references of both layers over the given slides' written layers; returns the number of slides."""
    folder = Path(folder)
    metas = [json.loads((folder / s / "fields.json").read_text()) for s in names]
    n = len(metas)
    for name in LAYERS:
        parts = []
        for s, m in zip(names, metas):
            e = next(e for e in m["fields"] if e["name"] == name)
            parts.append(fl.decode((folder / s / f"{name}.png").read_bytes(), e["lo"], e["hi"]))
        if not any(np.isfinite(p).any() for p in parts):
            print("no finite values, no reference:", name)
            continue
        fl.write_ref(folder, ref_key(name), f"cohort: {n} Phase 1 slides", n, parts)
    return n


def slide_groups(names: list[str]) -> pd.DataFrame:
    """slide, group: the phase1_groups.csv group where present, else "stage <s>" (phase1_ordinal.csv); stage 4 first."""
    groups = pd.read_csv(HERE / "phase1_groups.csv").set_index("slide")["group"]
    stage = pd.read_csv(HERE / "phase1_ordinal.csv").set_index("slide")["stage"]
    st = stage.reindex(names)
    lst = pd.DataFrame({"slide": names, "stage": st.to_numpy()})
    lst["group"] = [groups[s] if s in groups.index else (f"stage {int(v)}" if pd.notna(v) else "")
                    for s, v in zip(lst["slide"], lst["stage"])]
    return lst.sort_values(["stage", "slide"], ascending=[False, True])[["slide", "group"]]


CHECK_COLUMNS = ["slide", "n_classes_stored", "n_classes_recomputed", "max_abs_persistence_diff", "error"]


def check_rows(names: list[str], process) -> list[dict]:
    """``process(slide)`` of each slide, its check row; a slide that raises gets a row with NaN counts and difference
    and the exception in ``error`` (empty for the others), so that one bad slide does not lose its task's rows."""
    t0, out = time.time(), []
    for slide in names:
        try:
            row = {**process(slide), "error": ""}
        except Exception as e:  # noqa: BLE001 - recorded, reported by refs
            row = {"slide": slide, "n_classes_stored": np.nan, "n_classes_recomputed": np.nan,
                   "max_abs_persistence_diff": np.nan, "error": f"{type(e).__name__}: {e}"}
            print(f"{slide} FAILED: {row['error']}", flush=True)
        out.append(row)
        print(f"{slide} {time.time() - t0:.0f}s", flush=True)
    return out


def merge_checks(check_dir: Path, names: list[str]) -> pd.DataFrame:
    """The task check CSVs merged; refuses (SystemExit) unless they hold every slide of ``names`` exactly once. Stale
    files of a run with a larger NTASK show up as duplicates: clear out/phase1/display_check/ before a rerun with
    another NTASK."""
    files = sorted(Path(check_dir).glob("check_*.csv"))
    if not files:
        raise SystemExit(f"no check files in {check_dir}: run all tasks first")
    check = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    if "error" not in check:
        check["error"] = ""
    check["error"] = check["error"].astype(object).fillna("").astype(str)  # all-empty reads back as NaN floats
    dup = sorted(set(check.loc[check["slide"].duplicated(), "slide"]))
    missing = sorted(set(names) - set(check["slide"]))
    extra = sorted(set(check["slide"]) - set(names))
    if dup or missing or extra:
        raise SystemExit(f"display check incomplete: {len(missing)} missing {missing[:5]}, {len(dup)} duplicate "
                         f"{dup[:5]}, {len(extra)} unexpected {extra[:5]} (from {len(files)} files)")
    return check.sort_values("slide").reset_index(drop=True)[CHECK_COLUMNS]


def run(task: int, ntask: int) -> None:
    t0 = time.time()
    rows, f, types = pr.cohort()
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    out = check_rows(pr.chunk(slides(), task, ntask), lambda s: display_slide(s, rows, f, types))
    pd.DataFrame(out, columns=CHECK_COLUMNS).to_csv(CHECK_DIR / f"check_{task:03d}.csv", index=False)
    print(json.dumps({"task": task, "n_slides": len(out), "seconds": round(time.time() - t0, 1)}))


def refs() -> None:
    names = slides()
    missing = [s for s in names if not (VIEWER / s / "fields.json").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} slides without layers, e.g. {missing[:3]}: run all tasks first")
    check = merge_checks(CHECK_DIR, names)  # before anything is written
    n = write_refs(VIEWER, names)
    check.to_csv(OUT / "display_check.csv", index=False)
    slide_groups(names).to_csv(OUT / "viewer_slides.csv", index=False)
    bad = check[~(check["max_abs_persistence_diff"] < 1e-9) | (check["error"] != "")]
    print(f"{n} slides referenced; display_check: {len(check)} slides, {len(bad)} with a difference >= 1e-9, "
          f"a count or key mismatch, or an error")
    if len(bad):
        print(bad.to_string(index=False))


def main(argv: list[str]) -> None:
    if argv[:1] == ["run"]:
        run(int(argv[1]), int(argv[2]))
    elif argv[:1] == ["refs"]:
        refs()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
