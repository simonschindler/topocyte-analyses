"""Draw the 6 nodular + 6 control development set (prompt 4.1) from the reviewed cohort table, with a fixed seed.

Nodular: reviewed stage 4, architecture nodular, include_primary yes, with HistoPLUS cells.
Controls: clean_control_candidate and not control_pool_excluded, outside the review queue, with cells. Each dev
nodular slide gets one control matched exactly on Hardy scale, sex and age bracket; if none is left, on Hardy scale
and sex; then on Hardy scale alone. The development set takes no part in the Phase 1 tests.

Writes dev_set.csv (slide, group, matched_to, match_level). No ages beyond the table's 10-year brackets are read.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REVIEWED = HERE / "review" / "liver_cohort_review_reviewed.csv"
CELLS = HERE / "recon" / "out" / "cells_per_slide.csv"
SEED = 20261127
N_DEV = 6
MATCH = [("Hardy Scale", "Sex", "Age Bracket"), ("Hardy Scale", "Sex"), ("Hardy Scale",)]


def groups(table: pd.DataFrame, with_cells: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    has = table["Tissue Sample ID"].isin(with_cells)
    nodular = table[(table["fibrosis_stage_reviewed"] == "4") & (table["architecture_reviewed"] == "nodular")
                    & (table["include_primary"] == "yes") & has]
    controls = table[(table["clean_control_candidate"] == "True") & (table["control_pool_excluded"] == "False")
                     & (table["review_order"] == "") & has]
    return nodular, controls


def draw(nodular: pd.DataFrame, controls: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cases = nodular.iloc[rng.permutation(len(nodular))[:n]]
    pool = controls.copy()
    rows = []
    for _, case in cases.iterrows():
        rows.append({"slide": case["Tissue Sample ID"], "group": "nodular", "matched_to": "", "match_level": ""})
        for level, keys in enumerate(MATCH):
            hit = pool[np.logical_and.reduce([pool[k] == case[k] for k in keys])]
            if len(hit):
                pick = hit.iloc[rng.integers(len(hit))]
                pool = pool.drop(pick.name)
                rows.append({"slide": pick["Tissue Sample ID"], "group": "control",
                             "matched_to": case["Tissue Sample ID"], "match_level": "+".join(keys)})
                break
        else:
            raise ValueError(f"no control left for {case['Tissue Sample ID']}")
    return pd.DataFrame(rows)


def main() -> None:
    table = pd.read_csv(REVIEWED, dtype=str, keep_default_na=False)
    with_cells = set(pd.read_csv(CELLS, usecols=["slide"])["slide"])
    nodular, controls = groups(table, with_cells)
    dev = draw(nodular, controls, N_DEV, SEED)
    dev.to_csv(HERE / "dev_set.csv", index=False)
    print(f"nodular {len(nodular)}, control pool {len(controls)}; seed {SEED}")
    print(dev.to_string(index=False))


if __name__ == "__main__":
    main()
