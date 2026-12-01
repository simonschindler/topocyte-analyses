# MAE Summary Page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A self-contained `report_mae.html` that shows the stage MAE of every Phase 2 model (and the ridge baselines)
in three plots and one table, all numbers computed from the saved out-of-fold predictions.

**Architecture:** `report/mae.py` loads predictions and computes MAE, per-stage MAE and paired ΔMAE with slide
bootstraps into one tidy table, `out/mae/mae.csv`. The ridge baselines, which the eval never saved, are recomputed by
`report/mae_ridge.py` in a Slurm job into `out/mae/ridge_preds.csv`. `report/build_mae.py` reads `out/mae/mae.csv`
and renders the page with `report/parts.py` (stamp, table, forest_svg, size check) and matplotlib SVG figures.

**Tech Stack:** Python 3 in the study `.venv` (pandas, numpy, matplotlib 3.11, scikit-learn), Slurm sbatch, pytest.

**Spec:** `docs/superpowers/specs/2026-12-01-mae-summary-design.md`

## Global Constraints

- Metric: MAE only = mean over slides of |pred − stage|, raw prediction (not clipped), then mean over the 3 repeats.
- 95% CI: bootstrap over slides, `togl_config.N_BOOT` draws, percentile 2.5/97.5. One draw of slide indices is
  shared by the 3 repeats and, for paired ΔMAE, by both models (as `togl_eval.paired`). Seed `20261201`.
- Reference "always predict stage 0": MAE = mean true stage over the 502 slides. Computed, never typed.
- Matched pairs (Δ = topological − control; negative = topology helps): togl−control,
  togl_regstrong−control_regstrong, togl_regv2−control_regv2, gfl−gfl_values, gfl_h01−gfl_values, gfl_h1−gfl_values.
  togl_regweak: "no matched control".
- Runs: `togl_sym` (composition) and `togl_fm_sym` (Virchow2) in full; `togl` and `togl_fm` (one-way) are shown grey
  and labelled "superseded by 4.5". A model whose 3 repeats are not all complete is left out and listed as
  "incomplete" in the table.
- The page says in one line that Phase 1 fitted no stage predictor and so has no MAE.
- Model display names come from `report.phase2_sections.MODEL`, graph names from `report.phase2_sections.VARIANT`.
- `report_mae.html` at the study root, committed, ≤ 25 MB (`parts.check_size`); its stamp must be clean, so
  `parts.NOT_CODE` must also exclude `report_mae.html` and `report_mae.html.tmp`.
- Every number on the page comes from `out/mae/mae.csv`, never typed. Never write exact ages or
  `restricted_info.csv` fields.
- Compute through `sbatch` only (≤ 8 CPUs, ≤ 64 GB; `--export`, `--dependency`, `-q`, `--wrap` are refused). Set
  environment variables inside the sbatch script. Use the study `.venv`; never clean the uv cache.
- Never commit `out/`. Commit as `git -c user.name="simonschindler" -c user.email="simon.schindler97@gmx.de" commit`
  with the trailers `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_012KivaVUPCGdYXsYKMD5qmR`. Never push.
- Run test files one at a time (the whole-directory pytest of the study hangs).

## Review Focus

- **A stage with no slides in a run** (stage 3 is absent everywhere): per-stage MAE lists only the stages present
  (0, 1, 2, 4), and stage 3 never appears as an empty or NaN column. Test: `test_per_stage_lists_present_stages_only`.
- **Predictions outside 0–4** (regressors overshoot): MAE uses the raw value, so a prediction of −1 on stage 0 counts
  as 1. Test: `test_mae_uses_raw_predictions`.
- **Slides in a different order in the two models of a pair**: the paired bootstrap aligns on slide ID, not on row
  position. Test: `test_paired_aligns_on_slide`.
- **An incomplete model** (a missing fold file): left out of the plots and listed as "incomplete". Test:
  `test_incomplete_model_is_flagged`.
- **The ridge rows are identical in the sym and one-way runs**: they are drawn once per graph, not twice. Test:
  `test_ridge_once_per_graph`.

---

### Task 1: MAE computation and the ridge baselines

**Files:**
- Create: `gtex-liver-topo-gnn/report/mae.py`, `gtex-liver-topo-gnn/report/mae_ridge.py`,
  `gtex-liver-topo-gnn/report/mae_compute.sbatch`
- Test: `gtex-liver-topo-gnn/report/test_mae.py`

**Interfaces:**
- Consumes: `togl_eval.oof(model, repeat, out)`, `togl_eval.ridge_oof(repeat, splits, stats_)`,
  `togl_eval.ridge_fm_oof(repeat, splits)` (needs `TOGL_VARIANT=fm` at import, set inside the sbatch), and
  `togl_config.N_BOOT`. The `stats_` for `ridge_oof` are built as in `togl_eval.main` (phase1 stats joined with
  `phase1_ordinal.csv` stage).
- Produces:
  - `out/mae/ridge_preds.csv`, columns `graph,model,repeat,slide,y,pred`. The composition ridge appears under both
    graphs (same values), and the Virchow2 ridge under `fm` only.
  - `mae.load_runs(root: Path) -> dict[(graph, run, model), list[pd.DataFrame] | None]`. graph is "comp" or "fm",
    run is "sym" or "oneway", and each frame is indexed by slide with columns y, pred. Ridge entries are read from
    `ridge_preds.csv` under run "sym" only. None means incomplete.
  - `mae.mae(preds: list[pd.DataFrame]) -> float`.
  - `mae.boot_ci(preds, n_boot, seed) -> (lo, hi)`.
  - `mae.per_stage(preds) -> dict[float, float]`, covering present stages only.
  - `mae.paired(a, b, n_boot, seed) -> (delta, lo, hi)`, aligned on slide.
  - `mae.summary(root: Path, n_boot: int, seed: int) -> pd.DataFrame`, written to `out/mae/mae.csv`. Columns:
    `kind` (overall | stage | paired | reference | incomplete), `graph`, `run`, `model`, `other` (control of a pair),
    `stage`, `value`, `lo`, `hi`, `n_slides`.

- [ ] **Step 1: Write the failing tests** in `report/test_mae.py`, on a fixture of 3 repeats × 6 slides written to
  `tmp_path` in the preds layout:
  - `test_mae_uses_raw_predictions`: one repeat with y=[0,0], pred=[-1,0.5] gives `mae == 0.75`.
  - `test_mae_means_over_repeats`: repeats with MAE 0.5, 1.0 and 1.5 give 1.0.
  - `test_boot_ci_contains_estimate_and_is_reproducible`: lo ≤ mae ≤ hi, and the same seed gives the same (lo, hi).
  - `test_per_stage_lists_present_stages_only`: with stages {0, 1, 4}, the keys are exactly {0.0, 1.0, 4.0}.
  - `test_paired_aligns_on_slide`: b is a with its rows shuffled, so `paired(a, b)` gives `(0.0, 0.0, 0.0)`.
  - `test_incomplete_model_is_flagged`: delete one fold file, and `summary` has a `kind == "incomplete"` row for that
    model and no overall row.
  - `test_ridge_once_per_graph`: `summary` has exactly one overall row per (graph, ridge model).
  - `test_reference_is_mean_stage`: the reference row value equals the mean of y.
- [ ] **Step 2: Run them; expect FAIL** (module missing).
  `cd gtex-liver-topo-gnn && .venv/bin/python -m pytest -q report/test_mae.py`
- [ ] **Step 3: Implement `report/mae.py`** with the signatures above. Vectorise the bootstrap as an index matrix of
  shape (n_boot, n_slides) applied to each repeat's |error| vector. Compute the reference per graph from the gin
  predictions' y.
- [ ] **Step 4: Implement `report/mae_ridge.py`** (writes `out/mae/ridge_preds.csv`) and `report/mae_compute.sbatch`:
  shortq, 4 CPUs, 16G, 1 h. It runs `export TOGL_VARIANT=fm`, then `mae_ridge.py`, then
  `python -m report.mae --write` (or an equivalent `__main__`) to write `out/mae/mae.csv`, and prints its row count.
- [ ] **Step 5: Run the tests; expect PASS.** Then `sbatch --wait report/mae_compute.sbatch`. `--wait` may print
  "broker did not answer"; confirm with `sacct -n -X -o JobID,State | grep <id>`. Check that `out/mae/mae.csv` has
  overall rows for 12 models × 2 graphs (sym), 8 × 2 (one-way) and 3 ridge rows, that the reference is ≈ 0.43, and
  record the gin and togl MAEs of each graph in the report.
- [ ] **Step 6: Commit** `report/mae.py report/mae_ridge.py report/mae_compute.sbatch report/test_mae.py` with the
  message `gtex-liver-topo-gnn: MAE of every Phase 2 model (report/mae.py)`.

### Task 2: The page

**Files:**
- Create: `gtex-liver-topo-gnn/report/build_mae.py`, `gtex-liver-topo-gnn/report/build_mae.sbatch`
- Modify: `gtex-liver-topo-gnn/report/parts.py:31-32` (NOT_CODE adds `report_mae.html`, `report_mae.html.tmp`),
  `gtex-liver-topo-gnn/README.md` (one line: what `report_mae.html` is and its two rebuild commands)
- Test: `gtex-liver-topo-gnn/report/test_build_mae.py`
- Output (committed): `gtex-liver-topo-gnn/report_mae.html`

**Interfaces:**
- Consumes: `out/mae/mae.csv` (Task 1 columns); `parts.stamp`, `parts.stamp_html`, `parts.table`, `parts.forest_svg`,
  `parts.check_size`, `parts.esc`; `phase2_sections.MODEL`, `phase2_sections.VARIANT`.
- Produces: `build_mae.render(df: pd.DataFrame, stamp: dict) -> str` (the page) and `build_mae.main()`, which writes
  `report_mae.html` through a `.tmp` file and `parts.check_size`.

Page content, in order:
1. A header with the title "Phase 2 models: stage prediction error (MAE)", the stamp, a 3-line explanation of MAE
   (raw prediction, mean over 3 repeats, 95% bootstrap CI over slides) and the Phase 1 line.
2. **Figure 1**, overall MAE per model. One panel per graph, horizontal dot and CI. Sym models are coloured, one-way
   models grey with "(one-way, superseded by 4.5)". Ridge rows are marked. A dashed vertical line shows
   "always predict stage 0 (MAE x.xx)", with the value taken from the reference row.
3. **Figure 2**, MAE by true stage for the sym models. One panel per graph: x = stage (0, 1, 2, 4), one line or dot
   group per model, with n slides per stage in the x tick labels.
4. **Figure 3**, paired ΔMAE against the matched control. Use `parts.forest_svg` with one forest per graph, the
   caption "negative = the topological model errs less", and a "no matched control" note for togl_regweak.
5. **The table**: every overall row (graph, run, model, MAE, CI, n), then the incomplete models if any.
6. **Rebuild**: `sbatch report/mae_compute.sbatch` then `sbatch report/build_mae.sbatch`, from `gtex-liver-topo-gnn/`.

Figures are matplotlib SVG (`format="svg"`) inlined as text, with no fonts embedded (`svg.fonttype = "none"`), and
use the CSS of the existing reports (`report/style.css`, inlined).

- [ ] **Step 1: Write the failing tests** in `report/test_build_mae.py`, on a small synthetic `mae.csv`-shaped frame:
  - `test_page_has_three_figures_and_table`: two `<svg` per figure for Figures 1 and 3 and one figure block for
    Figure 2, plus a `<table`.
  - `test_reference_value_from_frame`: the reference value from the frame appears formatted as `0.43x`.
  - `test_oneway_labelled_superseded`: the one-way rows carry "superseded by 4.5".
  - `test_phase1_line_present`: the page contains "Phase 1 fitted no stage predictor".
  - `test_no_typed_numbers`: change one value in the frame, and the rendered page changes at that place.
  - `test_not_code_excludes_mae_report`: `report_mae.html` matches a pattern in `parts.NOT_CODE`.
- [ ] **Step 2: Run them; expect FAIL.** `.venv/bin/python -m pytest -q report/test_build_mae.py`
- [ ] **Step 3: Implement `report/build_mae.py`, the `parts.NOT_CODE` change and `report/build_mae.sbatch`**
  (shortq, 2 CPUs, 8G, 30 min, `.venv/bin/python report/build_mae.py`).
- [ ] **Step 4: Run the tests; expect PASS.** Also run `report/test_report_parts.py` (NOT_CODE changed).
- [ ] **Step 5: Commit the code and the README line**:
  `gtex-liver-topo-gnn: MAE summary page builder`.
- [ ] **Step 6: Build from the clean tree** with `sbatch --wait report/build_mae.sbatch`. Check that the stamp shows
  the commit from Step 5 and is not "uncommitted", and that the size is ≤ 25 MB. Check that 5 numbers on the page
  match `out/mae/mae.csv`.
- [ ] **Step 7: Commit `report_mae.html`** with the message
  `gtex-liver-topo-gnn: report_mae.html from <sha>`.
