# Experiment Reports and Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build two self-contained, generated, committed HTML reports (Phase 1: fixed PH; Phase 2: learned
filtrations). Extend the liver viewer so that map layers are rescalable, slides carry model scores and can be
filtered by them, and report figures link to the same view.

**Architecture:** Map layers are written once, as value-encoded PNGs plus per-reference percentile sidecars, by the
study's renderers. The viewer colours them in the browser, and the report builder reads the same arrays to draw
static images. A one-off metadata snapshot (`report/run_metadata.json`) and fixed panels (`report/panel_phase*.csv`)
are committed, so the report build is offline and deterministic. `report/build_report.py` assembles one HTML file
per phase from `out/` files only.

**Tech Stack:** Python 3.13 (study `.venv`: numpy, pandas, matplotlib, Pillow, scipy), viewer = stdlib `http.server` +
ES modules + OpenSeadragon (chromatic-domains venv, has openslide), pytest, Slurm `sbatch`.

**Spec:** `docs/superpowers/specs/2026-11-30-experiment-reports-design.md` (approved by Simon on 2026-11-30). Read it
first; section numbers below refer to it.

Paths: `S` = `topocyte-analyses/gtex-liver-topo-gnn/`, `V` = `topocyte-analyses/gtex-liver-viewer/`. Study tests run
with `S/.venv/bin/python -m pytest`; viewer tests with `gtex-liver-chromatic-domains/.venv/bin/python -m pytest`
from `V`.

## Global Constraints

- Each report must be **≤ 25 MB**. The build fails above **45 MB**. The pre-push limit is 50 MB per file.
- Never write exact ages or any `restricted_info.csv` field anywhere. Slide IDs, stage, fold, predictions and Hardy
  category are allowed.
- **Commit only at the commit steps below, and push only after Simon has seen the file list.** Never commit `out/`,
  `logs/`, `secrets/`, `wandb/`, `dcgm-gpu-stats-*.out`, `*.npz`/`*.npy` or data.
- Compute goes through `sbatch` only (≤ 8 CPUs, ≤ 64 GB, arrays ≤ 100 tasks; `--export`, `--dependency` and `-q` are
  refused). Use `uv run --no-sync` or the existing `.venv`; never clean the uv cache.
- Learned layers use the **fold model's held-out slides** as their cohort reference; fixed fields use the whole
  cohort of their phase. Phase 1 uses its 585 slides, Phase 2 its 502.
- Report numbers come from files, never typed. A value found in no source renders as "not recorded".
- Superseded results (one-way edges, 4.1–4.4) stay visible and are labelled "superseded by 4.5".
- Do not modify `liver_cohort_review.csv`, raw data or existing topocyte outputs. Existing viewer tests must keep
  passing.

## Review Focus

- **A slide with no value for a layer** (e.g. a Virchow2 tile outside the composition mask, or no H1 region): the
  viewer and the report show it as transparent or "no data", never as the low end of the colour map. Owner: Task 2
  (`test_all_nan_layer_roundtrips_as_nodata`).
- **A constant layer** (lo == hi, as in the constant-input warnings of the render job): encoding must not divide by
  zero, and colouring shows one colour. Owner: Task 2 (`test_constant_layer_encodes_without_nan`).
- **A slide shown in the viewer that has no row in `scores.csv`** (e.g. a dev-set slide): the list shows "–" and the
  score filter excludes it without errors. Owner: Task 4 (`test_scores_api_omits_unknown_slides`).
- **A diverging layer (attribution) under slide scaling:** the range stays symmetric around 0 (±max of the two
  percentile magnitudes). Owner: Task 2 (`test_diverging_scaling_is_symmetric`), mirrored in `scaling.js`.
- **Rebuilding a report from a dirty working tree:** the header says "uncommitted working tree" instead of citing the
  commit as if it held the code. Owner: Task 8 (`test_stamp_marks_dirty_tree`).

---

### Task 1: Baseline commit and ignore rules

**Files:**
- Modify: `topocyte-analyses/.gitignore`
- Check: `S/.gitignore` (exists, untracked)

- [ ] **Step 1: Add the ignore rules.** Add these lines to the root `.gitignore`:
  - after `!gtex-liver-viewer/static/*.html`, add `!gtex-liver-topo-gnn/report_phase*.html`;
  - add `dcgm-gpu-stats-*.out`;
  - add `gtex-liver-topo-gnn/out/` and `gtex-liver-topo-gnn/wandb/` unless `S/.gitignore` already covers them.
- [ ] **Step 2: Verify the rules.** Run:
  ```bash
  cd topocyte-analyses
  for p in gtex-liver-topo-gnn/report_phase2.html gtex-liver-topo-gnn/dcgm-gpu-stats-d016-1.out \
    gtex-liver-topo-gnn/out/togl/results.json gtex-liver-topo-gnn/secrets/wandb.env gtex-liver-topo-gnn/logs/x.out; do
    git check-ignore -q "$p" && echo "ignored $p" || echo "TRACKABLE $p"; done
  ```
  Expected: only `report_phase2.html` is TRACKABLE.
- [ ] **Step 3: Run all study and viewer tests.** All must pass; this is the baseline.
- [ ] **Step 4: Stage the files and list them.**
  - Run `git add gtex-liver-topo-gnn gtex-liver-viewer .gitignore docs/superpowers`.
  - Run `git diff --cached --stat`, and list any staged file over 1 MB.
  - Stop and show Simon the list. Unstage anything data-like he points out.
- [ ] **Step 5: Commit.** Use `git commit -m "gtex-liver-topo-gnn: baseline of Phase 0-2 code and viewer field layers"`. Do not
  push until Simon says so.

### Task 2: Value-encoded field layers (study-side codec)

**Files:**
- Create: `S/field_layers.py`
- Test: `S/test_field_layers.py`

**Interfaces:**
- Produces:
  - `encode(values: np.ndarray) -> tuple[bytes, float, float]`
    - 2-D float array → RGBA8 PNG bytes, lo, hi.
    - lo and hi are the finite min and max of `values`; if hi == lo, hi = lo + 1e-12.
    - Each pixel holds q = round((x − lo) / (hi − lo) · 65534), with R = q >> 8, G = q & 255, B = 0 and A = 255.
    - NaN pixels are written as RGBA (0, 0, 0, 0).
    - The PNG carries no gAMA, iCCP or sRGB chunk, so browsers return the exact bytes.
  - `decode(png: bytes, lo: float, hi: float) -> np.ndarray` is the inverse; pixels with A = 0 become NaN.
  - `ref_percentiles(arrays: Iterable[np.ndarray]) -> list[float]`: 101 values (percentiles 0..100) over all finite values.
  - `write_ref(folder: Path, key: str, label: str, n_slides: int, arrays) -> None`: writes
    `folder/ref/<key>.json` = `{"label", "n_slides", "percentiles"}`.
  - `layer_entry(name, label, cmap, lo, hi, ref_key, diverging=False) -> dict`: returns `{"name", "label", "cmap",
    "encoding": "u16rg", "lo", "hi", "ref", "diverging"}`, for `fields.json`.
  - `scale_range(values, mode, ref_pct, p_from, p_to, diverging) -> tuple[float, float]`. This is the Python twin
    of `scaling.js` (Task 3), used by the report:
    - `mode` "cohort" reads percentiles from `ref_pct`; "slide" computes them from `values`;
    - when `diverging` is true, the range becomes (−m, m) with m = max(|a|, |b|).
- Keys: `ref_key` is `<layer_family>__<refset>`, for example `fm_gfl_filt_3__fold2` or `si_share__cohort`, and must
  match `[A-Za-z0-9_.-]+`.

- [ ] **Step 1: Write the failing tests:**
  - `test_roundtrip_error_below_one_step`: for a random field with NaNs, `abs(decode(*encode(v)) − v) ≤ (hi − lo)/65534`
    where finite, and NaN where NaN.
  - `test_all_nan_layer_roundtrips_as_nodata`
  - `test_constant_layer_encodes_without_nan`
  - `test_png_has_no_colour_chunks`: parse the chunk types and assert that none is in {gAMA, iCCP, sRGB, cHRM}.
  - `test_ref_percentiles_has_101_monotone_values`
  - `test_diverging_scaling_is_symmetric`
  - `test_cohort_scaling_reads_ref`: `scale_range(..., "cohort", pct, 2, 98, False) == (pct[2], pct[98])`.
- [ ] **Step 2: Run them and confirm they fail** (with an ImportError).
- [ ] **Step 3: Implement `S/field_layers.py`.** Write the PNG with Pillow and `optimize=True`; Pillow writes no colour
  chunks by default, which the test pins.
- [ ] **Step 4: Run the tests and confirm they pass.**
- [ ] **Step 5: Commit.** Use `git commit -m "field_layers: value-encoded map layers and reference percentiles"`.

### Task 3: Viewer colours value layers with cohort or slide scaling

**Files:**
- Create: `V/static/scaling.js` (pure functions)
- Modify: `V/static/fields.js`, `V/static/index.html` (scaling controls in the field box)
- Modify: `V/serve.py`: add the route `GET /api/fieldref/<key>`, which serves `<fields>/ref/<key>.json`; validate
  `key` against `[A-Za-z0-9_.-]+` and return 404 otherwise.
- Test: `V/test_viewer.py` (route tests)

**Interfaces:**
- Consumes: the `fields.json` layer entries and `ref/<key>.json` from Task 2.
- Produces (`scaling.js`):
  - `decodeLayer(imageData, lo, hi) -> Float32Array`
  - `scaleRange(values, mode, refPct, from, to, diverging) -> [lo, hi]` (same rules as `scale_range`)
  - `colourise(values, lo, hi, cmapStops) -> ImageData`, with NaN mapped to transparent.
- `fields.js` keeps the legacy path for layers that have no `encoding`.

- [ ] **Step 1: Write the failing server tests:**
  - `test_fieldref_serves_sidecar(tmp_path)`
  - `test_fieldref_rejects_bad_key(tmp_path)` (`../x` must give 404)
  - `test_field_png_served_unchanged_for_u16rg(tmp_path)` (the bytes are identical to the file)
- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement the route** in `make_handler`, next to the `/api/fields` routes (`V/serve.py:1626-1637`).
- [ ] **Step 4: Implement `scaling.js` and wire it into `fields.js`.**
  - Fetch the PNG with `fetch`, then `createImageBitmap(blob, {colorSpaceConversion: "none", premultiplyAlpha:
    "none"})`, draw it to an OffscreenCanvas and read it with `getImageData`.
  - Colourise the values and hand the result to OpenSeadragon as the image (`addSimpleImage` with a data or blob URL
    of the coloured canvas).
  - Controls in the field box:
    - mode, cohort or slide (default cohort);
    - from and to percentiles (defaults 2 and 98);
    - colour map (viridis, magma, RdBu_r; diverging layers default to RdBu_r).
  - Legend text: `"<label>; colours span percentiles <from>–<to> of <ref label>"` in cohort mode, `"... of this slide"`
    in slide mode.
  - Show the layer's fold reference in the legend.
- [ ] **Step 5: Run the server tests and confirm they pass.** Then do a manual check:
  - start a viewer on a fixture folder with one u16rg layer and one legacy layer;
  - in the browser, check that switching cohort/slide changes the contrast, NaN stays transparent, and the legacy layer
    still shows.
  - The repo has no JS runtime; record the check in the commit message.
- [ ] **Step 6: Commit.** Use `git commit -m "viewer: value-encoded field layers coloured in the browser, cohort or slide scaling"`.

### Task 4: Per-slide model scores, filters, fold, URL state

**Files:**
- Create: `S/togl_scores.py` (writes `S/out/scores.csv`)
- Modify: `V/serve.py` (`--scores PATH`, `GET /api/scores`), `V/static/app.js`, `V/static/index.html`
- Test: `S/test_togl_scores.py`, `V/test_viewer.py`

**Interfaces:**
- `scores.csv` columns: `slide, variant, run, model, stage, fold_r0, pred_mean, pred_r0, pred_r1, pred_r2`.
  - `variant` is `comp` or `fm`; `run` is `oneway` or `sym`.
  - The rows come from `out/{togl,togl_fm,togl_sym,togl_fm_sym}/preds/<model>_r<k>_f<f>.csv`, columns `slide, y, pred`.
  - Only complete models are included (3 repeats × 5 folds).
  - `fold_r0` comes from `out/togl/splits.csv`.
- `/api/scores` returns `{"models": [{"variant", "run", "model"}...], "rows": {slide: {"stage", "fold_r0", "<variant>/<run>/<model>": pred_mean, ...}}}`.
  Slides that are not in the shown cohort are left out.
- URL state: `?slide=<id>&layer=<name>&scale=cohort|slide&from=<p>&to=<p>`, restored on load. The page writes the
  state back with `history.replaceState`, so a copied URL reproduces the view.

- [ ] **Step 1: Write the failing tests:**
  - `test_scores_table_has_one_row_per_slide_and_model`: on fixture preds for 2 models × 3 repeats × 5 folds, check
    `pred_mean` equals the mean of the three repeats.
  - `test_incomplete_model_is_left_out`
  - `test_scores_api_omits_unknown_slides`
  - `test_scores_option_must_be_a_file`
- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement `togl_scores.py main()`, `--scores` and `/api/scores`.**
- [ ] **Step 4: Implement the UI in `app.js` and `index.html`:**
  - a model chooser (variant/run/model);
  - slide-list columns for predicted stage and error (pred − stage), sortable;
  - filters:
    - predicted-stage range;
    - error range;
    - fold;
    - disagreement |pred_a − pred_b| ≥ x for two chosen models.
  - On the open slide, a small table of every model's pred_mean against the true stage.
  - URL state as above.
- [ ] **Step 5: Run the tests and confirm they pass.** Then check manually in the browser:
  - filter "stage 0, TOGL sym comp predicted > 2";
  - reload with the copied URL and confirm the same view comes back.
- [ ] **Step 6: Commit.** Use `git commit -m "viewer: per-slide model scores, score and fold filters, URL state"`.

### Task 5: Re-render Phase 2 layers with values

**Files:**
- Modify: `S/togl_fm_render.py`, `S/togl_render.py`
- Create: `S/togl_render_values.sbatch` (an array over the 4 output folders: `togl`, `togl_fm`, `togl_sym`,
  `togl_fm_sym`; ≤ 8 CPUs, ≤ 32 GB, `shortq`)
- Modify: `S/start_togl_fm_viewer.sh`: also pass `--scores out/scores.csv`

**Interfaces:**
- Consumes: `field_layers.encode / write_ref / layer_entry` from Task 2.
- Produces:
  - `out/<run>/viewer/<slide>/fields.json`, with u16rg entries for every learned layer;
  - `out/<run>/viewer/ref/*.json`, one per layer family and reference set:
    - learned layers: per fold model, `__fold<f>`;
    - `si_share`: `__cohort`.
  - The report reads these same PNGs and refs.

- [ ] **Step 1: Write the failing test.** `test_render_writes_u16_layers_and_refs` (`S/test_togl_render.py`): run the
  render on a 3-slide fixture with fake export npz files and graphs. Assert that every layer entry has
  `encoding == "u16rg"`, that every `ref` key resolves to a file, and that decoded values match the exported `F` to
  within one step.
- [ ] **Step 2: Run it and confirm it fails.**
- [ ] **Step 3: Switch both renderers to `field_layers`.** Keep the layer names, the labels and `meta.layers` placement
  unchanged. Write the refs after a first pass over all slides; refs need every slide of a fold model, so render in two
  passes, values then refs.
- [ ] **Step 4: Run the test and confirm it passes.** Then submit the render job and the scores job (`togl_scores.py`,
  in the same sbatch or a separate one). Spot-check one slide in the viewer.
- [ ] **Step 5: Commit.** Use `git commit -m "TOGL renderers: value-encoded layers with fold-model references"`.
  - **Order:** Phase 2 layers for `gfl_h01` exist only after the H1 runs finish. Rerun the `togl_fm_sym` render task
    then.

### Task 6: Phase 1 display recompute (fields and enclosed regions)

**Files:**
- Create: `S/phase1_display.py`, `S/phase1_display.sbatch` (an array ≤ 100 tasks over the 585 slides, `shortq`)
- Test: `S/test_phase1_display.py`

**Interfaces:**
- Consumes:
  - `phase1_run.cohort()`, `phase1_run.primary(xy, types, codes)` (frozen `phase1_config` settings);
  - `persistence_compare.grid_h1`;
  - the region rule of `phase1_stats.enclosed_regions`: the 4-connected component of {field < birth} that holds the
    death bin.
- Produces, per slide in `out/phase1/viewer/<slide>/`:
  - layer `stromal_immune_frac` (u16rg);
  - layer `h1_region_pers`: per bin, the persistence of the most persistent finite class whose region contains it,
    NaN elsewhere;
  - `fields.json`, with `ref` keys `stromal_immune_frac__cohort` and `h1_region_pers__cohort`.
- It also writes `out/phase1/display_check.csv` with `slide, n_classes_stored, n_classes_recomputed,
  max_abs_persistence_diff`.
- Statistics are **not** recomputed or changed.

- [ ] **Step 1: Write the failing tests:**
  - `test_region_layer_holds_max_enclosing_persistence`: on a synthetic field with two nested rings, the inner region
    gets the larger persistence.
  - `test_recompute_matches_stored_classes`: on one real slide through the fixture path, `max_abs_persistence_diff < 1e-9`
    against `out/phase1/classes/<slide>.csv.gz`. Skip the test if the cohort file is absent.
- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement `phase1_display.py run TASK NTASK`** (chunked as `phase1_run.chunk`) and `phase1_display.py refs`,
  which writes the cohort refs after all tasks.
- [ ] **Step 4: Run the tests and confirm they pass.** Then submit the array, then `refs`.
  - Check that `display_check.csv` has every `max_abs_persistence_diff` below 1e-9.
  - Any slide above that goes into the report's known issues; do not fix it silently.
- [ ] **Step 5: Commit.** Use `git commit -m "Phase 1 display layers: stromal + immune field and enclosed regions, recomputed for display"`.

### Task 7: Panels and run metadata snapshot

**Files:**
- Create: `S/report/panel.py`, `S/report/panel_phase1.csv`, `S/report/panel_phase2.csv`
- Create: `S/report/fetch_run_metadata.py`, `S/report/run_metadata.json`, `S/report/fetch_run_metadata.sbatch`
- Create: `S/report/thumbnails.py`. It runs in the chromatic-domains venv (openslide) and writes
  `S/out/report_cache/he_<slide>.png`, 600 px wide, for the panel slides only.
- Test: `S/report/test_panel.py`

**Interfaces:**
- `panel.py draw phase1|phase2`:
  - Seeds are fixed in the file: `SEED_PHASE1 = 20261130`, `SEED_PHASE2 = 20261201`.
  - Phase 2: 3 slides per stage in (0, 1, 2, 4), drawn from `out/togl/splits.csv` slides with
    `numpy.random.default_rng(SEED).choice(..., replace=False)` per stage, in sorted slide order.
  - Phase 1: from `phase1_groups.csv`, 10 `nodular`, all `non_nodular_fibrosis` (4) and 10 `control`.
  - Columns: `slide, stage, group, order` (`order` = position within its stratum). The first slide of each stage
    (`order == 0`) is the per-experiment subset.
  - It refuses to overwrite an existing CSV unless `--redraw` is given.
- `run_metadata.json`: `{"<run group>/<model>/r<k>/f<f>": {"job_id", "hardware", "seconds", "source": "log"|"wandb"}}`
  - Sources: logs, where they hold `"seconds"`, then W&B runs (project `topocyte-analyses`; groups `togl-minimal`,
    `togl-fm`, `togl-minimal-sym`, `togl-fm-sym`, and the Phase 1/1b runs in group `gtex-liver-topo-gnn`).
  - The W&B key comes from `secrets/wandb.env`; never print it.
  - Missing entries are simply absent; the report renders them as "not recorded".

- [ ] **Step 1: Write the failing tests:**
  - `test_phase2_panel_is_three_per_stage_and_reproducible`: drawing twice gives the same list.
  - `test_phase1_panel_counts` (10 / 4 / 10)
  - `test_panel_refuses_overwrite`
- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement the scripts.** Then, in order:
  - draw both panels and commit the CSVs **before** any figure is built;
  - submit the metadata job and the thumbnails job.
- [ ] **Step 4: Run the tests and confirm they pass.** Inspect `run_metadata.json`: no field may contain an age or a
  donor-level table.
- [ ] **Step 5: Commit.** Use `git commit -m "report: fixed panels (seeded) and run metadata snapshot"`.

### Task 8: Report builder core

**Files:**
- Create: `S/report/build_report.py`, `S/report/parts.py`, `S/report/style.css`
  - Copy `style.css` from the `<style>` block of `S/phase1_report.html` and inline it at build time.
- Create: `S/report/build_report.sbatch` (`shortq`, 4 CPUs, 16 GB)
- Test: `S/report/test_report_parts.py`

**Interfaces:**
- `parts.py`:
  - `stamp(repo: Path) -> dict`: returns `{"commit", "dirty": bool, "built": iso date}`. "dirty" is
    `git status --porcelain -- gtex-liver-topo-gnn gtex-liver-viewer` being non-empty, ignoring untracked `out/`.
  - `table(df, caption, fmt) -> str`
  - `forest_svg(rows: list[dict(label, delta, lo, hi)], title) -> str`: inline SVG with a 0 line.
  - `map_png(values2d, lo, hi, cmap, width_px) -> str`: an `<img>` with a base64 PNG data URI. Use matplotlib
    colormaps, with NaN transparent.
  - `map_pair(layer_png_path, entry, ref, width_px) -> str`: cohort-scaled and slide-scaled images side by side
    (2–98 percentiles via `field_layers.scale_range`). The caption names slide, stage, fold model, layer, reference
    and range, plus the viewer link from `viewer_link(slide, layer, scale)`.
  - `viewer_link(slide, layer, scale, base="http://127.0.0.1:8766/") -> str`
  - `reproduce_block(entries: dict) -> str`: renders the commit, settings, commands, seeds, the SHA-256 of
    `splits.csv` and the label files, job IDs, hardware, hours, W&B group and output paths. A missing value renders as
    "not recorded".
  - `check_size(path, budget_mb=25, fail_mb=45) -> None`: prints the size per section and raises above `fail_mb`.
- `build_report.py phase1|phase2`:
  - writes `S/report_phase1.html` or `S/report_phase2.html`;
  - refuses to build `phase2` if any model in its manifest lacks a complete `results.json` entry, or if any export
    folder in it is missing.

- [ ] **Step 1: Write the failing tests:**
  - `test_stamp_marks_dirty_tree` (on a temporary git repo)
  - `test_missing_value_renders_not_recorded`
  - `test_forest_svg_has_zero_line_and_one_row_per_comparison`
  - `test_map_pair_has_two_images_and_viewer_link`
  - `test_check_size_raises_above_limit`
- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement `parts.py` and the `build_report.py` skeleton**, with a manifest dict per phase listing
  sections and sources.
- [ ] **Step 4: Run the tests and confirm they pass.**
- [ ] **Step 5: Commit.** Use `git commit -m "report: builder core (stamp, tables, forest plots, map pairs, size check)"`.

### Task 9: Phase 1 report content

**Files:**
- Modify: `S/report/build_report.py` (the `phase1` manifest and its sections)

**Content** (spec 6.2). The sources are:
- `phase0_report.md`, `phase1_report.md`, `phase1b_report.md` and `phase1b_plan.md`, for the prose. Rewrite it into
  report sections; keep every number traceable by reading it from `out/phase1/results.json` and
  `out/phase1b/results.json`, never copying it from the markdown.
- The prompt's section 4.7, quoted as the pre-fixed criteria, and `phase1_config.py` for the values.
- The contact sheet: `panel_phase1.csv` × the Task 6 layers (field and region persistence, cohort and slide scaling)
  plus H&E thumbnails.
- The known issues include the 4-instead-of-5 non-nodular slides, and any disagreements found in `display_check.csv`.

- [ ] **Step 1: Write the failing test.** `test_phase1_report_numbers_match_results_json`: every number tagged
  `data-src="<json path>"` in the built HTML equals the value at that path.
- [ ] **Step 2: Run it and confirm it fails.**
- [ ] **Step 3: Write the sections.** Tag each generated number with `data-src`.
- [ ] **Step 4: Build and check.**
  - Build with `sbatch --wait report/build_report.sbatch phase1`; the test passes.
  - The size is ≤ 25 MB.
  - Open the file offline and read it through once.
- [ ] **Step 5: Commit.** Use `git commit -m "Phase 1 report"`, then show Simon the report before pushing.

### Task 10: Phase 2 report content

**Files:**
- Modify: `S/report/build_report.py` (the `phase2` manifest)

**Content** (spec 6.3). For each of 4.1–4.7, the manifest entry names:
- the results source: `out/togl`, `out/togl_fm`, `out/togl_sym` and `out/togl_fm_sym` `results.json` keys;
- the paired comparisons;
- the map folder and layers:
  - 4.1–4.4 read `out/togl/viewer` and `out/togl_fm/viewer` and are labelled superseded;
  - 4.5–4.7 read `out/togl_fm_sym/viewer`;
- the domain-metric source: `out/togl_domain_metrics.csv`, or `_sym.csv` for 4.5 onwards;
- the reproduce settings (`TOGL_VARIANT`, `TOGL_SYM`, mode, model names, sbatch files and array ranges);
- for 4.7, the hardware split: composition tasks 0–6 on GPU, the rest on CPU.

Each per-experiment section also states its status line: "exploratory (Phase 1 was NO-GO)". The cross-experiment
section 5 uses all 12 panel slides with H&E, `si_share`, and one row per experiment, along with the stripe check
outputs. The stripe check output must be written to a CSV first; extend `togl_stripe_check.py` to write
`out/togl_stripe_check[_sym].csv`. The domain metrics and the filtration–cell-type summaries go there too.

- [ ] **Step 1: Write the failing test.** `test_phase2_report_numbers_match_results_json` (same mechanism as Task 9),
  plus `test_superseded_sections_are_labelled`.
- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Write the sections.** Build only after the H1 runs, exports and Task 5's `togl_fm_sym` re-render have
  finished.
- [ ] **Step 4: Build and check.** Build with sbatch; the tests pass; the size is ≤ 25 MB (if not, drop slide scaling in
  4.1–4.4 first, as the spec says); read the report offline.
- [ ] **Step 5: Commit.** Use `git commit -m "Phase 2 report"`.

### Task 11: README, cross-study recap, final review

**Files:**
- Create: `S/README.md`. It covers what the study is; links to both reports; how to rebuild the reports (the sbatch
  commands of Tasks 6, 7, 5, 8–10, in order); how to start the viewers (`start_togl_fm_viewer.sh [run]` with
  `--scores`, and the Phase 1 display folder) and how to open the tunnel; and the test commands.
- Modify: `topocyte-analyses/EXPERIMENTS.md`. Correct "(kept out of git)" for this study, and add a two-line summary
  with the links.
- Modify: `V/README.md`, adding a section on value layers, scaling, `--scores` and URL state.

- [ ] **Step 1: Run every study and viewer test.** All must pass.
- [ ] **Step 2: Rebuild both reports from the committed tree.** The header must show a clean commit, not "uncommitted".
- [ ] **Step 3: Commit.** Use `git commit -m "gtex-liver-topo-gnn: README, recap, viewer docs"`. Show Simon
  `git log --stat origin/main..` and push only on his word.
