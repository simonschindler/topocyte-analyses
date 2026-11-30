# Experiment reports and viewer for the TOGL liver benchmark: design

Date: 2026-11-30. Study folder: `topocyte-analyses/gtex-liver-topo-gnn/` (below: "the study"). Viewer:
`topocyte-analyses/gtex-liver-viewer/`. Benchmark prompt: `gtex-liver-topo-gnn/togl_liver_benchmark_agent_prompt.md`
(below: "the prompt").

## 1. Intent

Simon (and possibly his PI) must decide, from the **model performance** and from **what the maps show**, whether
persistent homology is a valid direction for detecting or exploring fibrosis and cirrhosis in H&E whole-slide images.
He also wants to read, months from now, exactly what was done. Today the evidence is scattered: markdown reports per
phase (`phase0_report.md`, `phase1_report.md`, `phase1b_report.md`, `togl_report.md`, partly outdated), numbers in
`out/*/results.json`, settings in `togl_config.py`, environment variables, sbatch files and W&B, and maps only in the
viewer. Nothing after the first TOGL run is written up.

Deliverables:

1. Two static, self-contained HTML reports, committed to git:
   - **Phase 1 report** (fixed persistent homology): Phase 0 (review, reconnaissance, scar proxy), Phase 1 (cubical
     persistence of the scar-proxy field), Phase 1b (VLM collagen field). Both phases were NO-GO.
   - **Phase 2 report** (learned filtrations): TOGL on composition, TOGL on Virchow2, domain regulariser v1, v2,
     symmetrised-edge rerun, GFL with H0, GFL with H1.
2. Viewer changes so the full outputs (every slide, every layer) can be explored and judged: rescalable map colours,
   per-slide model scores, filtering by score, and links from report figures to the same view.

## 2. Readers and what they must be able to do

- Simon, now and in the future; his PI. Both know the project; the PI has not followed the day-to-day runs.
- After reading a report they can state, for each experiment: the question, what was run, the result with uncertainty,
  what the maps show on an unbiased set of slides, the known flaws, and how to rerun it.
- The report reads on its own, offline, without the cluster, W&B or this conversation. The Phase 2 report may point
  back to the Phase 1 report for the cohort, labels, splits and scar proxy (Simon: "pointing back is fine").
- The viewer is the second level: it needs the cluster (slides, cells), so it can never be the only place a map can
  be seen.

## 3. Goals, non-goals, anti-goals

Goals
- Every number in a report is generated from the output files by a script; nothing is typed by hand.
- Every experiment has a reproduce block sufficient to rerun it (commit, config values, environment, commands, seeds,
  hardware, compute used, output paths).
- Maps are shown on a **random but fixed** panel of slides, drawn with a recorded seed before any map is looked at
  for the report, and reused in every section (Simon's choice).
- Each map in the report appears with two colour scalings side by side: cohort scaling (comparable across slides)
  and slide scaling (contrast).
- Reports and their build script are in git.

Non-goals
- No new experiments, re-tuning or re-analysis beyond what the reports need to present existing outputs (exception:
  computing the panel and the per-slide score table).
- No interactive rescaling inside the report (that is approach C, not chosen); the viewer does that.
- No change to how the cell layers of the viewer work.

Anti-goals (would make this a failure even if it works)
- Picking example slides or filtrations because they look good.
- Presenting exploratory results as if they tested a pre-registered hypothesis, or writing decision criteria after
  the fact as if they had been fixed in advance. Where no criterion was fixed before a run, the report says so.
- Silently mixing superseded numbers (one-way-edge runs) with current ones.
- Exact donor ages, or any protected GTEx field, in a report, in git or in W&B.
- A report that needs the viewer, the cluster or W&B to be understood.

## 4. Constraints

- Git: the root `.gitignore` ignores `*.html` and `figures/` (reason the earlier `report.html` files stayed out; Simon:
  "this was a mistake"). Add exceptions for the two report files. The pre-push guard refuses any file over **50 MB**
  (`AGENT_PUSH_MAX_MB`). Each committed report version stays in history, so keep each report **≤ 25 MB**.
- Commit only when Simon asks. Nothing in the study is committed yet; the first report build will need a commit to
  cite, so the build step ends by asking Simon to commit.
- Slide IDs may appear in reports and git (the cohort table with all slide IDs is already tracked). Exact ages
  (`restricted_info.csv`) never appear. Stage, fold, predictions and Hardy scale category are fine.
- Learned filtrations are fold-model specific: filtration j of the fold-0 model and of the fold-1 model are unrelated
  functions. "Cohort" scaling for a learned layer means the slides held out by the same fold model (~100 slides).
  Fixed fields (stromal + immune share, cell-type shares, Phase 1 / 1b fields) use the whole cohort.
- Viewer: Python standard-library server (`serve.py`), plain ES modules in `static/`, OpenSeadragon; runs in the
  chromatic-domains venv; read-only on data. Existing tests (`test_viewer.py`, `test_tissues.py`) must keep passing.
- Cluster rules: compute via `sbatch`; ≤ 8 CPUs, ≤ 64 GB per task; no raw data in git.
- Housekeeping found on the way: ~300 `dcgm-gpu-stats-*.out` files in the study folder need an ignore rule (do not
  delete without asking).

## 5. Approaches considered

Report:
- **A. One generated HTML file per phase, all figures embedded (chosen by Simon).** A Python script renders tables,
  inline SVG charts and maps (compressed raster images, base64) into `report_phase1.html` / `report_phase2.html`.
  One file to send or open offline; in git. Cost: each figure-changing rebuild adds the file size to history.
- B. HTML plus a `figures/` folder: smaller diffs, but not one file, and breaks when moved.
- C. A, plus embedded value arrays coloured in the page for an in-report scaling toggle: best reading, roughly double
  the figure work and a larger file. Not chosen; side-by-side cohort/slide images give most of the benefit.

Viewer:
- **Extend the existing viewer (chosen; the only sensible way).** A separate experiment viewer would duplicate the
  H&E, cells and slide machinery.

## 6. The reports

### 6.1 Shared form

- Built by `gtex-liver-topo-gnn/report/build_report.py {phase1|phase2}` from output files; run as a short sbatch job.
  Output at the study root: `report_phase1.html`, `report_phase2.html`.
- The build stamps the git commit and refuses to stamp a clean build if the tracked study files are dirty (it still
  builds, marked "uncommitted working tree" in the header).
- Visual style: reuse `phase1_report.html` (IBM Plex, single reading column, light/dark tokens). Charts as inline SVG.
- Every map figure caption names: slide, stage, fold model, layer, scaling reference and range, and a "view in viewer"
  link (slide + layer + scaling in the URL; see 7.4) plus the start command for the viewer.
- Exploratory results are labelled as exploratory. Superseded results stay in their section with a visible note
  pointing to the section that supersedes them.

### 6.2 Phase 1 report (prompt section 8, "After Phase 1")

0. Verdict (half a page): question, outcome (NO-GO, NO-GO for 1b), what it means for the PH question.
1. Question and the go/no-go criteria exactly as fixed in the prompt (4.7) and `phase1_config.py` before the run.
2. Cohort and exclusions; label review (Phase 0); scar proxy and its justification; development set and the
   parameters chosen on it; groups and matching.
3. Methods: field, cubical persistence (H1 superlevel / H0 sublevel and their consistency), statistics, baselines,
   tests 1–8, nulls.
4. Results: one table with tests 1–8, null distributions, dose-response plot, sensitivity analyses; plain pass/fail
   against 4.7.
5. Contact sheet (prompt 4.6): 10 nodular, 5 non-nodular fibrosis, 10 control slides (random within group, recorded
   seed) with the stromal field and the regions of the most persistent classes.
6. Phase 1b: the VLM collagen field, setup, results, reading, caveats, the fix found on the way.
7. Known issues and what was not done.
A. Reproducibility appendix (as 6.4).

### 6.3 Phase 2 report (prompt section 8, "After Phase 2")

0. Verdict: what was tested, what came out, what it means for the PH question. One summary table: each topological
   model against its matched control and against GIN and ridge, Δ Spearman with 95% CI, current (symmetrised) runs.
1. Status and question. Phase 2 ran after a Phase 1 NO-GO, so **all of Phase 2 is exploratory**; the prompt's
   pre-registered primary comparison (cell-level Delaunay graph, GIN ± TOGL) was **not run**; seed/fold stability of
   learned maps (prompt 5.2) was **not done**. Decision criteria: state per experiment whatever was fixed before it
   ran (e.g. the key control); where nothing was, say so.
2. Data: points back to the Phase 1 report for cohort, labels and splits; describes the two graphs (100 µm composition
   grid, 15 features; 112 µm Virchow2 tile graph, 64 label-free PCs) and why Virchow2 (UNI absent for all slides).
3. Shared methods: GIN, TOGL layer, capacity control, GFL readout and the `gfl_values` control, persistence
   implementation and its tests (H0 vs GUDHI; H1 by duality vs GUDHI cubical), training protocol, evaluation metrics,
   paired bootstrap CIs.
4. Experiments, one section each, in the order they ran: 4.1 TOGL composition; 4.2 TOGL Virchow2; 4.3 regulariser v1;
   4.4 regulariser v2 (with the scan-stripe finding); 4.5 symmetrised rerun (discovers and fixes the one-way edges,
   supersedes the numbers of 4.1–4.4); 4.6 GFL H0; 4.7 GFL H1. Each with the same parts:
   why / hypothesis · what changed from the previous experiment · settings · results table + paired CIs · domain
   metrics where computed · example maps (4 panel slides, one per stage, all 8 filtrations, cohort and slide scaling)
   · reading · known flaws · reproduce block.
5. Map evidence across experiments: the full 12-slide panel, each with an H&E thumbnail and the stromal + immune share
   as reference, next to the maps of each experiment; filtration–cell-type correlations; the stripe check.
6. Known issues, one place: one-way edges before 4.5; v2 Virchow2 stripes; PCA fitted on all slides (label-free,
   transductive); many comparisons without correction; mixed GPU/CPU hardware within the H1 runs; v1 regulariser gamed.
A. Reproducibility appendix (6.4).

### 6.4 Reproducibility content (both reports)

Per experiment: git commit; config values actually used (from the config module and environment variables, e.g.
`TOGL_VARIANT`, `TOGL_SYM`); exact commands (sbatch file, array range, mode, index mapping); seeds and splits file
(with SHA-256 of `splits.csv` and of the label files); job IDs; hardware per task (GPU model or CPU) and GPU/CPU hours
summed from the logs' `seconds` fields; W&B group; output paths. Report-wide: environment (`requirements*.txt` and a
`pip freeze` of `.venv` / `.venv-gpu` captured at build time), data sources (paths, slide counts), how to rebuild the
report, how to start the viewer on the report's layers.

### 6.5 Panels

- Phase 2: 3 slides per stage (0, 1, 2, 4) = 12, drawn with numpy `default_rng(seed)` from the 502 benchmark slides,
  seed and list saved in `report/panel_phase2.csv` (committed) before any figure is built. Per-experiment sections use
  the first slide of each stage (4); section 5 uses all 12.
- Phase 1: the prompt's contact sheet groups (10 nodular, 5 non-nodular fibrosis, 10 controls) from
  `phase1_groups.csv`, random within group, seed and list in `report/panel_phase1.csv`.
- Panel draws are code (`report/panel.py`) run once; re-drawing requires changing the seed in the file, which shows
  in git.

### 6.6 Size budget

Target ≤ 25 MB per report. Maps at a fixed display width (builder: ~240 px for small multiples, ~600 px for the H&E
reference) as WebP or PNG with a limited palette; the build prints the size per section and fails above 45 MB.

## 7. The viewer

### 7.1 Map layers carry values, the browser colours them

- Today each field PNG has its colours baked in at render time (`togl_fm_render.py`, `run_scar_fields.py`), so the
  browser cannot rescale. New encoding: each layer stores 16-bit values, value = lo + (hi − lo) · v / 65534. Because
  browsers reduce 16-bit PNGs to 8 bits, v is split over two bytes of an ordinary RGBA PNG (R = high byte, G = low
  byte, A = 0 for no data; the plan pins this as `encoding: "u16rg"`). `fields.json` per layer gets the `encoding`,
  `lo`, `hi` and a `ref` block.
- Legacy colour PNGs keep working (`encoding` absent = baked colours), so older studies' fields need no re-render.
- The browser decodes the PNG into a canvas and colours it client side.

### 7.2 Scaling controls (the same as for cell values)

- Modes: **cohort** (fixed percentiles of the layer's reference set) or **slide** (percentiles of this slide's own
  values); adjustable lower/upper percentile (default 2–98); colour map choice; diverging maps (attributions) stay
  symmetric around 0.
- Cohort percentiles are precomputed at render time per layer and reference set and stored in a sidecar
  (`<fields>/ref/<layer>.json`: percentiles 0, 1, …, 100). Reference set: the fold model's held-out slides for learned
  layers, the whole cohort for fixed fields. The legend names the reference ("cohort: 101 slides of fold model 2").
- Show the fold model on the slide and allow filtering the slide list by fold, since learned maps compare only within
  one fold model.

### 7.3 Model scores per slide

- New `serve.py --scores scores.csv`: long table `slide, variant, model, stage, fold_r0, pred_mean, pred_r0, pred_r1,
  pred_r2` (out-of-fold predicted stage per repeat and their mean), written by a small script from `out/*/preds`.
- Slide list: choose one model (and variant) whose predicted stage and error (pred − stage) show as columns; sort by
  them.
- Filter: model, range of predicted stage or of error, fold; plus "disagreement" between two chosen models
  (|pred_a − pred_b|).
- Open slide: a compact table of all models' predictions for that slide next to its true stage.

### 7.4 Links

- URL query carries slide, layer, scaling mode and percentiles (e.g. `?slide=…&layer=…&scale=cohort&from=2&to=98`);
  the page restores that state on load. Report captions use these links (relative to `http://127.0.0.1:8766/`) and
  state the tunnel and start command.

### 7.5 Which folder the viewer serves

- `start_togl_fm_viewer.sh [run]` already takes the output folder (default `togl_fm_sym`). The report's figures and the
  viewer read the same exported arrays, so a figure and its viewer view show the same values.

## 8. Files and places

- Design: this file. Plan: next to it, after approval.
- Study: `report/build_report.py`, `report/panel.py`, `report/panel_phase{1,2}.csv`, `report/templates/` (if any),
  `report/build_report.sbatch`; outputs `report_phase1.html`, `report_phase2.html`; `scores.csv` under `out/` (not in
  git; regenerated). A study `README.md` with how to rebuild reports and start viewers (repo convention).
- Repo: `.gitignore` exceptions for `gtex-liver-topo-gnn/report_phase*.html` and an ignore rule for
  `dcgm-gpu-stats-*.out`; `EXPERIMENTS.md` line "report.html … (kept out of git)" corrected for this study.
- Viewer: `serve.py` (`--scores`, field encoding, ref sidecars), `static/fields.js` (decode + colour + scaling UI),
  `static/app.js` / `index.html` (score columns, filters, URL state); README section; tests.
- Renderers: `togl_fm_render.py` (and the Phase 1 field renderers as needed) write u16 layers and ref sidecars.

## 9. Decided by Simon

Two documents (Phase 1, Phase 2), each self-contained, Phase 2 may point back; reports in git; approach A; random but
fixed panel; maps with cohort and slide scaling side by side in the report; viewer: cohort/slide percentile scaling
like the cell values, per-slide model scores, filtering by score (score = out-of-fold predicted stage).

Answered by Simon after the builder check:
- **Code provenance: option (a).** Commit now and cite that commit. Each experiment's reproduce block states plainly
  that the code as it was at run time was not recorded. It also gives the settings that select that experiment in the
  committed code (for example `TOGL_VARIANT=comp TOGL_SYM=0`, model name, mode and index). There is no rerun to
  verify equivalence.
- **Baseline commit first:** before any change, commit the current study code and the uncommitted viewer work
  (about 380 lines), with the `.gitignore` fixes. This gives the new viewer work a clean base and the reports a commit
  to cite. Excluded: `out/`, `logs/`, `secrets/`, `wandb/`, `dcgm-gpu-stats-*.out` and anything data-like. Simon
  reviews the file list before the push.
- **Phase 1 recompute allowed:** a CPU job recomputes the `stromal_immune_frac` field and its persistence, with the
  frozen Phase 1 settings, for the 585 slides. It writes the fields (u16 layers and reference percentiles) and the
  regions of the most persistent classes, for display only. No statistic is recomputed or changed. If a recomputed
  value disagrees with the stored Phase 1 classes, the report says so.

## 10. My calls (correct if wrong)

- Phase 0 belongs to the Phase 1 report.
- Experiments in run order (a lab record), superseded numbers kept but flagged.
- Panel sizes (12 for Phase 2: 3 per stage; Phase 1: the prompt's 10 / 5 / 10 contact sheet).
- Per-experiment sections show 4 panel slides × 8 filtrations × 2 scalings; the full 12 only in the cross-experiment
  section, with an H&E thumbnail.
- 25 MB budget per report; GPU/CPU hours from job logs.
- Fold filter in the viewer; disagreement filter between two models.
- A study README following the repo convention; no separate progress.md (the reports are the record).

Added after the builder check:
- **Build order:** Phase 1 report first. Phase 2 is built once the GFL-H1 runs and exports are complete, so the build
  script needs no partial-results path. It refuses to build when an expected `results.json` model or export folder is
  missing.
- **Run metadata without logs:** `logs/` is gitignored and incomplete; for example, the first composition TOGL run's logs are
  missing. A one-off job `report/fetch_run_metadata.py` reads W&B once (runtime, hardware, config per run; W&B holds
  no donor identifiers) and job logs where present. It writes `report/run_metadata.json`, which is committed. The
  build reads only that file and stays offline. A value found in neither source shows as "not recorded".
- **Maps in 4.1–4.4** are from the models that produced those numbers (one-way edges: `out/togl/viewer`,
  `out/togl_fm/viewer`, `out/togl_fm/filtrations*`), labelled as superseded. 4.5 onward use the symmetrised exports.
  If the size budget is exceeded, 4.1–4.4 drop slide scaling first.
- **Phase 1 contact sheet:** the primary field `stromal_immune_frac` (as fixed in `phase1_config.py`). All 4
  non-nodular fibrosis slides (`phase1_groups.csv` has 4, not 5; the report says so), plus 10 nodular and 10 controls.
  Phase 1's cohort (585 slides with classes) is the reference set for its cohort scaling.

## 11. Left to the builder

Image format and pixel sizes within the budget; the HTML templating approach (plain Python string building or a
template library already in the venv); chart details; how `fields.js` decodes 16-bit PNGs (canvas, or a small PNG
decoder if browsers clamp to 8 bits); exact layout of the score columns and filter controls; test design.
