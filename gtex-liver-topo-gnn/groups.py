"""Phase 1 groups (prompt 4.1) from the reviewed table, with the development set (dev_set.csv) held out.

- nodular: reviewed stage 4, architecture nodular, include_primary yes, with cells.
- control: CONTROLS_PER_CASE per nodular case from the clean pool (clean_control_candidate, not
  control_pool_excluded, outside the review queue, with cells). Hardy scale always matches exactly; then the best
  available of: same sex and age bracket, same sex and adjacent bracket, other sex and same bracket, ... (score =
  2 x sex mismatch + bracket distance), random among ties (SEED). Cases with the fewest exact candidates choose first,
  and each case gets its first control before any case gets its second, so the scarce strata share fairly.
- non_nodular_fibrosis: reviewed architecture non_nodular_fibrosis at stage 3 or 4.
- ordinal: every slide with cells and a stage (reviewed where present, else draft), outside the dev set; at stages 3
  and 4 only nodular architecture; at stage 0 only the clean control pool (Simon); review-queue slides only with
  include_primary yes (prompt 2). Flags kept so the
  rows can be re-selected.

Writes phase1_groups.csv (the matched groups) and phase1_ordinal.csv. Age is only the table's 10-year bracket.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from dev_set import CELLS, REVIEWED, groups
from phase1_config import CONTROLS_PER_CASE, SEED

HERE = Path(__file__).resolve().parent
BRACKETS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79"]
LEVEL = {0: "exact", 1: "adjacent age", 2: "other sex", 3: "other sex, adjacent age"}


def score(case: pd.Series, pool: pd.DataFrame) -> pd.Series:
    age = (pool["Age Bracket"].map(BRACKETS.index) - BRACKETS.index(case["Age Bracket"])).abs()
    return 2 * (pool["Sex"] != case["Sex"]).astype(int) + age


def match(cases: pd.DataFrame, pool: pd.DataFrame, per_case: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pool = pool.copy()
    exact = {i: int((score(c, pool[pool["Hardy Scale"] == c["Hardy Scale"]]) == 0).sum()) for i, c in cases.iterrows()}
    order = sorted(cases.index, key=lambda i: (exact[i], rng.random()))
    rows = []
    for round_ in range(per_case):
        for i in order:
            case = cases.loc[i]
            same = pool[pool["Hardy Scale"] == case["Hardy Scale"]]
            if same.empty:
                raise ValueError(f"no control left with the Hardy scale of {case['Tissue Sample ID']}")
            s = score(case, same)
            best = s[s == s.min()].index
            pick = best[rng.integers(len(best))]
            rows.append({"slide": pool.loc[pick, "Tissue Sample ID"], "group": "control",
                         "matched_to": case["Tissue Sample ID"], "match_score": int(s.min()),
                         "match_level": LEVEL.get(int(s.min()), f"score {int(s.min())}"), "round": round_ + 1})
            pool = pool.drop(pick)
    return pd.DataFrame(rows)


def stage(table: pd.DataFrame) -> pd.Series:
    reviewed = pd.to_numeric(table["fibrosis_stage_reviewed"], errors="coerce")
    draft = pd.to_numeric(table["fibrosis_stage_draft"].str.split("_").str[0], errors="coerce")
    return reviewed.fillna(draft)


def main() -> None:
    table = pd.read_csv(REVIEWED, dtype=str, keep_default_na=False)
    with_cells = set(pd.read_csv(CELLS, usecols=["slide"])["slide"])
    dev = set(pd.read_csv(HERE / "dev_set.csv")["slide"])
    nodular, pool = groups(table, with_cells)
    nodular = nodular[~nodular["Tissue Sample ID"].isin(dev)]
    pool = pool[~pool["Tissue Sample ID"].isin(dev)]
    controls = match(nodular, pool, CONTROLS_PER_CASE, SEED)
    contrast = table[(table["architecture_reviewed"] == "non_nodular_fibrosis")
                     & table["fibrosis_stage_reviewed"].isin(["3", "4"])
                     & table["Tissue Sample ID"].isin(with_cells) & ~table["Tissue Sample ID"].isin(dev)]
    keep = ["Tissue Sample ID", "Hardy Scale", "Sex", "Age Bracket", "fibrosis_stage_reviewed",
            "complete_nodule_in_piece"]
    out = pd.concat([
        nodular[keep].assign(group="nodular"),
        table[table["Tissue Sample ID"].isin(controls["slide"])][keep].assign(group="control"),
        contrast[keep].assign(group="non_nodular_fibrosis"),
    ]).rename(columns={"Tissue Sample ID": "slide"})
    out = out.merge(controls.drop(columns="group"), on="slide", how="left")
    out.to_csv(HERE / "phase1_groups.csv", index=False)

    t = table[table["Tissue Sample ID"].isin(with_cells) & ~table["Tissue Sample ID"].isin(dev)].copy()
    t["stage"] = stage(t)
    in_queue = t["review_order"] != ""
    t["include"] = t["stage"].notna() & (~in_queue | (t["include_primary"] == "yes"))
    t.loc[t["stage"] >= 3, "include"] &= t["architecture_reviewed"] == "nodular"
    clean = (t["clean_control_candidate"] == "True") & (t["control_pool_excluded"] == "False")
    t.loc[t["stage"] == 0, "include"] &= clean  # Simon, 2026-11-27: stage 0 only from the clean control pool
    ordinal = t[["Tissue Sample ID", "stage", "include", "Hardy Scale", "architecture_reviewed",
                 "include_primary", "control_pool_excluded"]].rename(columns={"Tissue Sample ID": "slide"})
    ordinal.assign(in_queue=in_queue.values).to_csv(HERE / "phase1_ordinal.csv", index=False)

    print(out["group"].value_counts().to_string())
    print(controls["match_level"].value_counts().to_string())
    print("ordinal (include):", ordinal[ordinal["include"]].groupby("stage").size().to_dict())
    print("stage 3-4 in the queue left out by include_primary = no:",
          int(((t["stage"] >= 3) & in_queue & (t["include_primary"] == "no")
               & (t["architecture_reviewed"] == "nodular")).sum()))


if __name__ == "__main__":
    main()
