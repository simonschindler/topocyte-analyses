"""Per-slide held-out predictions of every complete TOGL-study model, for the viewer's score columns and filters
(gtex-liver-viewer/serve.py --scores).

Reads out/{togl,togl_fm,togl_sym,togl_fm_sym}/preds/<model>_r<k>_f<f>.csv (columns slide, y, pred; written by
togl_train.py, each slide predicted by the fold model that held it out) and out/togl/splits.csv (slide, repeat,
fold). A model is kept only when all 3 repeats x 5 folds are there; one still training is left out. Writes
out/scores.csv, one row per slide and model:

    slide, variant (comp | fm), run (oneway | sym), model, stage (y), fold_r0 (the slide's fold in repeat 0),
    pred_mean (mean of the three repeats), pred_r0, pred_r1, pred_r2

    gtex-liver-topo-gnn/.venv/bin/python togl_scores.py [--out out]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SETS = {"togl": ("comp", "oneway"), "togl_fm": ("fm", "oneway"), "togl_sym": ("comp", "sym"),
        "togl_fm_sym": ("fm", "sym")}
REPEATS, FOLDS = 3, 5
PRED = re.compile(r"(?P<model>.+)_r(?P<repeat>\d+)_f(?P<fold>\d+)\.csv")
COLUMNS = ["slide", "variant", "run", "model", "stage", "fold_r0", "pred_mean"] + [f"pred_r{k}" for k in range(REPEATS)]


def pred_files(folder: Path) -> tuple[dict[str, list[Path]], list[str]]:
    """The pred files of each complete model in ``folder``, and the models left out as incomplete."""
    found: dict[str, dict[tuple[int, int], Path]] = {}
    for path in sorted(folder.glob("*.csv")) if folder.is_dir() else []:
        match = PRED.fullmatch(path.name)
        if match:
            found.setdefault(match["model"], {})[(int(match["repeat"]), int(match["fold"]))] = path
    want = {(k, f) for k in range(REPEATS) for f in range(FOLDS)}
    complete = {m: [files[key] for key in sorted(want)] for m, files in found.items() if set(files) == want}
    return complete, sorted(set(found) - set(complete))


def scores(out: Path) -> pd.DataFrame:
    """The scores table (``COLUMNS``) of every complete model under ``out``."""
    splits = pd.read_csv(out / "togl" / "splits.csv", dtype={"slide": str})
    fold_r0 = splits[splits["repeat"] == 0].set_index("slide")["fold"]
    tables = []
    for name, (variant, run) in SETS.items():
        complete, _ = pred_files(out / name / "preds")
        for model, paths in complete.items():
            preds = pd.concat(
                [pd.read_csv(p, dtype={"slide": str}).assign(repeat=int(PRED.fullmatch(p.name)["repeat"]))
                 for p in paths], ignore_index=True,
            )
            if preds.duplicated(["slide", "repeat"]).any():
                raise ValueError(f"{out / name / 'preds'}: {model} predicts a slide twice in one repeat")
            wide = preds.pivot(index="slide", columns="repeat", values="pred").reindex(columns=range(REPEATS))
            wide.columns = [f"pred_r{k}" for k in range(REPEATS)]
            table = wide.reset_index().assign(variant=variant, run=run, model=model)
            table["pred_mean"] = wide.mean(axis=1, skipna=False).to_numpy()
            tables.append((table, preds[["slide", "y"]]))
    if not tables:
        return pd.DataFrame(columns=COLUMNS)
    stages = pd.concat([y for _, y in tables]).drop_duplicates()
    if stages["slide"].duplicated().any():
        slide = stages.loc[stages["slide"].duplicated(), "slide"].iloc[0]
        raise ValueError(f"the preds give {slide} more than one stage (y)")
    stage = stages.set_index("slide")["y"]
    table = pd.concat([t for t, _ in tables], ignore_index=True)
    table["stage"] = table["slide"].map(stage)
    table["fold_r0"] = table["slide"].map(fold_r0).astype("Int64")
    return table[COLUMNS].sort_values(["variant", "run", "model", "slide"], ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=HERE / "out", help="the study's out/ folder (default: %(default)s)")
    args = parser.parse_args(argv)
    for name in SETS:
        _, incomplete = pred_files(args.out / name / "preds")
        for model in incomplete:
            print(f"{name}/{model}: not all {REPEATS} repeats x {FOLDS} folds, left out", flush=True)
    table = scores(args.out)
    path = args.out / "scores.csv"
    table.to_csv(path, index=False)
    n_models = len(table.drop_duplicates(["variant", "run", "model"]))
    print(f"{path}: {len(table)} rows, {table['slide'].nunique()} slides, {n_models} models", flush=True)


if __name__ == "__main__":
    main()
