# Self-supervised filtration learning on liver (shallow pass) Implementation Plan

> **Closed 2026-12-02:** stopped after Task 4 at the Task 3 gate (no null passed, null 3 included). Tasks 5-10 not run. See `gtex-liver-ssl-filtrations/RESULT.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Learn GFL filtrations on liver tile graphs without labels, by training them to tell real slides from
arrangement-destroying nulls, then look at them, probe them against stage beyond composition, and check their
stability.

**Architecture:** A new study folder `gtex-liver-ssl-filtrations/` that imports the GFL, persistence, rendering and
evaluation code of `../gtex-liver-topo-gnn` read-only. Pipeline: dev-slide graphs, then nulls, then the null-validity
gate (stop point), then the model and fit check (stop point), then runs R1 to R3, then frozen diagrams and viewer
layers, then probe, stability and report. Every heavy step is an sbatch job; outputs go to
`gtex-liver-ssl-filtrations/out/` (git-ignored).

**Tech Stack:** Python with torch, torch_geometric, numba (existing `../gtex-liver-topo-gnn/.venv`), scikit-learn,
scipy, Slurm.

**Spec:** `docs/superpowers/specs/2026-12-02-ssl-filtrations-design.md` (approved 2026-12-02).

## Global Constraints

- Compute only through sbatch: at most 8 CPUs, 64G and 100 array tasks; no `-q`, `--dependency`, `--export` or
  `--wrap`. Sbatch scripts live inside the study folder. No compute on the login node, tests included: run them
  with `sbatch --wait run_tests.sbatch <file>`.
- Ask Simon before anything over 100 GPU-hours. This plan runs on CPU (shortq, 12 h limit).
- Never write exact ages anywhere. Stage, Hardy category, slide IDs and folds are allowed. No W&B logging in this
  pass.
- Do not modify anything in `../gtex-liver-topo-gnn` (code or `out/`), Shreshta's repo, or raw data. Import only.
  Dev-slide graphs are written to this study's own `out/`.
- No stage or Hardy label may be read before Task 8 (probe). Nulls, gate, objective, K, survival and training are
  label-free. Graph files carry `y`: dev graphs store NaN, and training code never reads `y`.
- Fixed in `ssl_config.py` before any training, and never changed after seeing results:
  - model: K = 16, HIDDEN = 64, LR = 1e-3, WEIGHT_DECAY = 1e-4, EPOCHS = 60, BATCH = 8 slides (16 graphs),
    DECORR = 0.1;
  - nulls: BLOCK_SIZES = (3, 6, 12), DISK_RADII = (1, 3, 6), MIN_PERMUTED = 0.5;
  - gates: GATE_AUROC = 0.60, FIT_LO = 0.60;
  - survival: SURVIVE_STD = 0.05, SURVIVE_DAUROC = 0.01;
  - probe: P0 = P1 = 0.1, MIN_BASIN = 4 tiles, H1_AREA_MM2 = (0.2, 7.0), PROBE_ALPHA = 10.0, KMEANS_K = 16;
  - seeds: SEEDS = (0, 1, 2), FIT_SEED = 20261202, N_BOOT = 2000, FIT_DRAWS = 4.
- Commit identity per command: `git -c user.name="simonschindler" -c user.email="simon.schindler97@gmx.de" commit`,
  with the trailers `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_012KivaVUPCGdYXsYKMD5qmR`. Never push.
- **Stop points:** report to Simon and stop if the fm gate fails (Task 3), if the fit check fails (Task 5; export the
  dev viewer layers as a diagnostic first), or if no exact null passes (Task 3; null 3 needs his word).
- Failed results are reported as such.

## Review Focus

1. **Tiny tissue pieces and slides with few whole blocks.** Nulls must return the identity on pieces smaller than b,
   and training must skip a slide for that b when its permuted share is below MIN_PERMUTED, not crash or train on an
   unchanged copy. Pinned by `test_small_piece_identity` and `test_skip_low_permuted` (Tasks 2 and 5).
2. **Exactness of the pointwise argument.** With gin_layers = 0, real and null must give the same sorted filtration
   values (to 1e-5), including the OFFSET tie-break. Pinned by `test_pointwise_same_values` (Task 4).
3. **Comp and fm graph formats differ** (`rc` versus `ij` + `tissue`; pieces only in fm). The loader and nulls must
   treat comp as a single piece. Pinned by `test_load_both_formats` (Task 1).
4. **Seam cue in the real slide.** The gate's seam statistic for a real slide must use the seam edges of an
   independent, unapplied null draw. Otherwise real and null are measured on different edge sets and the gate is
   biased. Pinned by `test_seam_uses_unapplied_draw` (Task 3).
5. **The probe sees only fixed summaries.** Changing a stage label must not change any feature the probe builds.
   Pinned by `test_features_label_free` (Task 8).

## File structure (all in `gtex-liver-ssl-filtrations/`)

| File | Responsibility |
|---|---|
| `ssl_config.py` | paths and every fixed constant above; sys.path entry for `../gtex-liver-topo-gnn` |
| `graphs.py` | slide lists; build dev graphs; `load_graph` for both formats |
| `nulls.py` | block permutation, disk swap, seam edges |
| `gate.py` | non-topological statistics, gate CV, null selection |
| `ssl_model.py` | `SSLNet` (pointwise or 1 GIN layer; h01 or values), decorrelation |
| `ssl_train.py` | pairs, training, fit check, survival, CLI entry points |
| `export.py` | frozen filtrations and diagrams per slide; dev viewer layers |
| `probe.py` | per-slide summaries, controls, ridge, paired comparisons |
| `stability.py` | seed matching |
| `build_report.py` | self-contained `report.html` |
| `*.sbatch`, `run_tests.sbatch`, `start_ssl_viewer.sh` | jobs, tests, viewer (port 8768) |
| `test_*.py` | one test file per module |
| `README.md` | question, how to run, results pointer |

---

### Task 1: Study scaffold, config, graphs

**Files:**
- Create: `gtex-liver-ssl-filtrations/{ssl_config.py, graphs.py, test_graphs.py, run_tests.sbatch, build_graphs.sbatch, README.md, .gitignore}`

**Interfaces:**
- Produces:
  - `ssl_config`: `TOPO` (Path to `../gtex-liver-topo-gnn`), `OUT` (study `out/`), and every constant in Global
    Constraints.
  - `graphs.train_slides() -> list[str]`: the 502 rows of `togl_graphs.slides()` plus the 12 slides of
    `TOPO/dev_set.csv`, sorted; 514 in total.
  - `graphs.dev_slides() -> list[str]`: the 12 dev slides.
  - `graphs.graph_path(slide: str, graph: str) -> Path`, where graph is "fm" or "comp": the benchmark graph under
    `TOPO/out/togl_fm/graphs` or `TOPO/out/togl/graphs`, or the dev graph under `OUT/graphs/<graph>/`.
  - `graphs.load_graph(slide: str, graph: str) -> torch_geometric.data.Data` with `x` (float32), `edge_index`
    (4-neighbour, symmetrised with `to_undirected`), `edge_index8` and `border` (from
    `togl_persistence.dual_edges`), `pos` (n, 2) int64 lattice coordinates, `piece` (n,) int64 (zeros for comp),
    `slide`. It never sets `y`.
  - `graphs.build_dev(graph: str) -> None`. For fm: set `togl_fm_graphs.OUT` to `OUT/"graphs_build_fm"`, call
    `tile_graph(slide, mean, comps, float("nan"))` with `TOPO/out/togl_fm/pca.npz`, then move the files into
    `OUT/graphs/fm/`. For comp: call `togl_graphs.cohort()`, `read_cells` and `grid_graph`, writing
    `x, edge_index, rc` and `y = nan` to `OUT/graphs/comp/`.
  - `run_tests.sbatch <test file>`: shortq, 4 CPUs, 16G, 30 min, runs
    `../gtex-liver-topo-gnn/.venv/bin/python -m pytest -q $1`.

- [ ] **Step 1: Write the failing tests** in `test_graphs.py`:
  - `test_train_slides_count`: `len(train_slides()) == 514`, there are no duplicates, and `set(dev_slides()) <= set(train_slides())`.
  - `test_load_both_formats`: write two tiny npz fixtures into `tmp_path` (fm-style with `ij`, `tissue`, two pieces; comp-style with `rc`), monkeypatch `graph_path`, and load both. Assert:
    - `edge_index` contains both directions;
    - `piece` is all zeros for comp and has two values for fm;
    - `not hasattr(g, "y") or g.y is None`.
  - `test_dev_graph_paths`: for a dev slide, `graph_path` points under `ssl_config.OUT`. For a benchmark slide, it points under `TOPO/out`.
- [ ] **Step 2:** Run `sbatch --wait run_tests.sbatch test_graphs.py`. Expected: FAIL (module `graphs` missing).
- [ ] **Step 3:** Implement `ssl_config.py` and `graphs.py`. Set `.gitignore` to `out/` and `logs/`.
- [ ] **Step 4:** Run the tests. Expected: 3 passed.
- [ ] **Step 5:** Write `build_graphs.sbatch` (shortq, 8 CPUs, 32G, 2 h; runs `graphs.py build fm` then
  `graphs.py build comp`) and submit it with `sbatch --wait`. Expected: 12 files in each of `out/graphs/fm` and
  `out/graphs/comp`, and `load_graph` works on each (a check line printed by the script).
- [ ] **Step 6: Commit** the study files (not `out/`): `feat(ssl): study scaffold, config, graph loading and dev graphs`.

### Task 2: Nulls

**Files:** Create `nulls.py` and `test_nulls.py`.

**Interfaces:**
- Consumes: `Data.pos` and `Data.piece` from Task 1.
- Produces:
  - `block_permute(pos, piece, b, rng) -> tuple[np.ndarray, float, np.ndarray]`. Returns:
    - `perm`, an index array: the null's features are `x[perm]`;
    - the permuted share;
    - `seam`, a bool mask over the 4-neighbour edges (edge order of `Data.edge_index`, passed in via `edges=`) that
      cross a block boundary.
    The full signature is `block_permute(pos, piece, b, rng, edges)`. Blocks of a random offset
    `(oy, ox) in [0, b)^2` per draw count only when all b×b positions are tiles of one piece. Whole blocks are
    permuted among themselves across the slide, and each moved block's content is rotated by a random multiple of
    90°. All other tiles map to themselves.
  - `disk_swap(pos, piece, r, rng, edges) -> same triple`. Disks of lattice radius r (the tiles within Euclidean
    distance ≤ r of a centre) that lie entirely in one piece are chosen greedily without overlap, in random order of
    centres. Their contents are permuted among the disks, with a random rotation by a multiple of 90° (disks are
    symmetric under these rotations).
  - `NULLS = {"block": block_permute, "disk": disk_swap}` and `SCALES = {"block": BLOCK_SIZES, "disk": DISK_RADII}`.

- [ ] **Step 1: Write the failing tests:**
  - `test_is_permutation`: for both nulls on a 20×20 lattice with b = 3 and r = 2, `sorted(perm) == range(n)`.
  - `test_composition_exact`: `np.sort(x[perm], 0) == np.sort(x, 0)` for random x.
  - `test_unblocked_fixed`: tiles outside every whole block or disk satisfy `perm[i] == i`.
  - `test_blocks_stay_in_piece`: with two pieces, `piece[perm] == piece` for tiles inside blocks and disks.
  - `test_small_piece_identity`: a 2×2 piece with b = 3 gives the identity and share 0.0.
  - `test_within_block_adjacency_kept`: two 4-neighbours inside one moved block are still 4-neighbours after the
    mapping.
  - `test_seed_reproducible`: the same rng seed gives the same output.
  - `test_seam_mask`: on a 6×6 lattice with b = 3 and a fixed offset (0, 0), the seam edges are exactly those that
    cross row or column 3.
- [ ] **Step 2:** Run the tests. Expected: FAIL (import error).
- [ ] **Step 3:** Implement `nulls.py`. Use numpy only.
- [ ] **Step 4:** Run the tests. Expected: 8 passed.
- [ ] **Step 5: Commit** `feat(ssl): block-permutation and disk-swap nulls`.

### Task 3: Null-validity gate (run, then stop point)

**Files:** Create `gate.py`, `test_gate.py` and `gate.sbatch`.

**Interfaces:**
- Consumes: `load_graph`, `train_slides`, `NULLS` and `SCALES`.
- Produces:
  - `smooth_stats(x, edges, seam) -> np.ndarray`. Columns, in order:
    - mean 4-neighbour feature distance;
    - Moran's I per feature channel;
    - seam contrast: mean distance on seam edges minus mean distance on the other edges (0 if either set is empty);
    - per-channel mean and variance.
  - `gate_rows(graph: str, null: str, scale: int, seed: int) -> pd.DataFrame`. Per slide, one real row and one
    null row (label 1 and 0). The real row's seam mask comes from a second, unapplied draw of the same null.
  - `gate_auroc(df) -> float`: `StandardScaler` + `LogisticRegression(max_iter=2000)` under `GroupKFold(5)` by
    slide, giving an out-of-fold AUROC.
  - `select(gate: pd.DataFrame) -> dict`. Per graph:
    - among rows with `auroc <= GATE_AUROC`, pick the smallest scale in tiles (block b, or disk diameter 2r + 1);
    - break ties by lower AUROC;
    - give `{"graph", "null", "scale", "auroc"}`, or `None` when nothing passes.
  - Outputs: `out/gate/gate.csv` (graph, null, scale, auroc, median permuted share, slides skipped below
    MIN_PERMUTED) and `out/gate/selected.json`.

- [ ] **Step 1: Write the failing tests:**
  - `test_seam_uses_unapplied_draw`: monkeypatch the null to record its calls. `gate_rows` calls it twice per
    slide, and only the first draw's `perm` is applied.
  - `test_gate_detects_full_shuffle`: on synthetic smooth fields (Gaussian-filtered noise on 30×30 lattices,
    40 slides), a full random shuffle gives `gate_auroc > 0.9`, and the identity "null" gives `gate_auroc` within
    0.5 ± 0.15.
  - `test_select_smallest_passing`: from a hand-made frame, `select` returns the smallest passing scale, and `None`
    for a graph where nothing passes.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement `gate.py`, with the CLI `gate.py run` (all graphs × nulls × scales, seed FIT_SEED) and
  `gate.py select`.
- [ ] **Step 4:** Run the tests. Expected: 3 passed.
- [ ] **Step 5:** Write `gate.sbatch` (shortq, 8 CPUs, 32G, 4 h) and run it with `sbatch --wait`. Expected:
  `out/gate/gate.csv` has 2 graphs × 6 rows, and `selected.json` exists.
- [ ] **Step 6: Commit** the code, then read `selected.json`:
  - fm is `None`: **stop** and report the gate table to Simon.
  - comp is `None`: drop R3 (ledger ruling) and continue.
  - nothing passes for either graph: stop. Null 3 needs Simon's word.

### Task 4: Model

**Files:** Create `ssl_model.py` and `test_ssl_model.py`.

**Interfaces:**
- Consumes: `gfl_model.GFLNet`, `gfl_model.mlp` and `GINConv` (from `TOPO`).
- Produces:
  - `SSLNet(n_in: int, k: int = 16, hidden: int = 64, gin_layers: int = 0, mode: str = "gfl_h01")`, a subclass of
    `GFLNet(n_in, hidden, k, mode)` with `mode in {"gfl_h01", "gfl_values"}`. It replaces `self.convs` with
    `gin_layers` GINConv layers (0 means pointwise: f = MLP of the tile's own features). Its `forward(data)` returns
    the real-vs-null logit per graph, unchanged from GFLNet's head.
  - `decorrelation(F: Tensor) -> Tensor`: the mean squared off-diagonal entry of the correlation matrix of F's
    columns (n × k), with columns standardised over tiles.

- [ ] **Step 1: Write the failing tests:**
  - `test_pointwise_has_no_convs`: `len(SSLNet(64).convs) == 0`, and `len(SSLNet(64, gin_layers=1).convs) == 1`.
  - `test_pointwise_same_values`: for a graph and its `block_permute` null (same edges and pos), the sorted
    `model.filtrations(·)` values agree to `atol=1e-5` per column.
  - `test_logit_shape_and_grad`: for a batch of 4 graphs, the logits have shape (4,), and `.sum().backward()` gives
    non-zero gradients on `model.filtration` parameters.
  - `test_decorrelation`: identical columns give a value near 1, and independent random columns (n = 5000) a value
    below 0.01.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement `ssl_model.py`.
- [ ] **Step 4:** Run the tests. Expected: 4 passed.
- [ ] **Step 5: Commit** `feat(ssl): SSLNet and decorrelation penalty`.

### Task 5: Training and fit check (run, then stop point)

**Files:** Create `ssl_train.py`, `test_ssl_train.py` and `fit.sbatch`.

**Interfaces:**
- Consumes: Tasks 1, 2 and 4; `out/gate/selected.json`.
- Produces:
  - `RUNS = {"R1": ("fm", 0, "gfl_h01"), "R2": ("fm", 1, "gfl_h01"), "R2v": ("fm", 1, "gfl_values"), "R3": ("comp", 0, "gfl_h01")}`,
    mapping a run name to (graph, gin_layers, mode).
  - `null_for(graph) -> (fn, scale)` from `selected.json`.
  - `make_pair(g, fn, scale, rng) -> tuple[Data, Data] | None`: the real graph (label 1) and its null copy
    (`x[perm]`, label 0, same edges and pos), or `None` when the permuted share is below MIN_PERMUTED.
  - `train(run: str, slides: list[str], seed: int) -> SSLNet`: a fresh null draw per slide and epoch; loss =
    `BCEWithLogits + DECORR * decorrelation(F)`; Adam with LR and WEIGHT_DECAY; EPOCHS; BATCH slides per step;
    `torch.manual_seed(seed)`. Saves to `out/models/<run>_s<seed>.pt`, with skipped slides logged.
  - `score(model, slides, graph, n_draws, seed) -> pd.DataFrame` with columns slide, draw, label, logit.
  - `fit_check() -> dict` for R1, seed FIT_SEED:
    - a slide-level `KFold(5, shuffle=True, random_state=FIT_SEED)` over `train_slides()`;
    - per fold, train on four fifths and score held-out slides with FIT_DRAWS null draws each;
    - AUROC over all held-out pairs, with a 95% CI by bootstrapping slides (N_BOOT);
    - writes `out/fit/fit_scores.csv` and `out/fit/fit.json` {auroc, lo, hi, pass: lo > FIT_LO}.
  - CLI: `ssl_train.py fit <fold>` (one fold per array task), `ssl_train.py fit_summary`, and
    `ssl_train.py train <run> <seed>`.

- [ ] **Step 1: Write the failing tests:**
  - `test_skip_low_permuted`: a graph made only of 2×2 pieces gives `make_pair(...) is None`.
  - `test_pair_labels_and_shared_edges`: the labels are 1 and 0, `edge_index` is identical, and `x` rows are a
    permutation of each other.
  - `test_train_tiny_runs`: training on 4 synthetic 12×12 graphs for 2 epochs (constants monkeypatched) returns a
    model and writes the checkpoint to `tmp_path`.
  - `test_fit_summary_ci`: from a hand-made scores frame with perfectly separated logits, `auroc == 1.0` and
    `pass is True`. With random logits, `pass is False`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement `ssl_train.py`.
- [ ] **Step 4:** Run the tests. Expected: 4 passed.
- [ ] **Step 5:** Write `fit.sbatch` (shortq, 8 CPUs, 32G, 8 h, `--array 0-4`; `OMP_NUM_THREADS=8`,
  `NUMBA_NUM_THREADS=8`) and run it with `sbatch --wait`. Then run `fit_summary` with `sbatch --wait` through
  `run_tests.sbatch`'s sibling `run_py.sbatch` (shortq, 4 CPUs, 16G, 1 h; runs `python "$@"`; created in this step).
  Expected: `out/fit/fit.json` exists.
- [ ] **Step 6: Commit** the code. If `pass` is false: run Task 7's dev viewer export for the fit fold-0 model as a
  diagnostic, then **stop** and report to Simon.

### Task 6: Runs R1 to R3 and survival

**Files:** Modify `ssl_train.py` and `test_ssl_train.py`. Create `runs.sbatch`.

**Interfaces:**
- Produces:
  - `survival(run, seed) -> pd.DataFrame` per filtration j, with columns:
    - `std`, the pooled std of F over all tiles of `train_slides()`;
    - `dauroc`, the AUROC on one fresh null draw per slide minus the AUROC with filtration j's diagram responses
      zeroed in `z` (pass `return_parts=True` and zero the columns of group j before the head);
    - `survives = std > SURVIVE_STD and dauroc > SURVIVE_DAUROC`.
  - Written to `out/runs/<run>_s<seed>/survival.csv`.
  - Jobs: R1 seeds 0, 1 and 2; R2, R2v and R3 seed 0 (R3 only if comp passed the gate).
- [ ] **Step 1: Write the failing test** `test_survival_flags_constant_filtration`: given a model whose filtration j
  is forced constant (zero weights and bias), `std[j] < SURVIVE_STD` and `survives[j]` is False.
- [ ] **Step 2:** Run it. Expected: FAIL.
- [ ] **Step 3:** Implement `survival` and the CLI `ssl_train.py survival <run> <seed>`.
- [ ] **Step 4:** Run the tests. Expected: all of `test_ssl_train.py` passes.
- [ ] **Step 5:** Write `runs.sbatch` (shortq, 8 CPUs, 32G, 8 h, `--array 0-5`; the task table is in the script:
  train, then survival) and run it with `sbatch --wait`. Expected: 6 checkpoints and 6 `survival.csv` files (5
  without R3).
- [ ] **Step 6: Commit** `feat(ssl): runs and filtration survival`.

### Task 7: Frozen diagrams and viewer layers

**Files:** Create `export.py`, `test_export.py`, `export.sbatch` and `start_ssl_viewer.sh`.

**Interfaces:**
- Consumes: checkpoints, `survival.csv`, `togl_persistence.death_and_basins`, `h1_pairs`, `togl_fm_render.tile_raster`
  (fm), `togl_render.write_layer` and `field_layers.write_ref`.
- Produces:
  - `diagrams(model, g) -> dict` of numpy arrays, written to `out/runs/<run>_s<seed>/diagrams/<slide>.npz` for
    every slide of `train_slides()`. Keys:
    - `F` (n, k);
    - `h0_birth`, `h0_death`, `h0_basin` (n, k): the bar of the class born at each vertex, NaN where there is none;
      essential classes have death NaN;
    - `h1_birth`, `h1_death`, `h1_area` (n, k), where area is the basin size in tiles from `h1_pairs`;
    - `n_tiles`, and `tile_mm2` (0.112² for fm, 0.1² for comp).
  - `viewer(run, seed)`: for the 12 dev slides only, one layer `<run>_f<j>` per surviving filtration (cmap
    "viridis", referenced to the 12 dev slides). Written to `out/viewer/<slide>/fields.json` with merged entries.
    Also writes `out/viewer_slides.csv` (column `slide`).
  - `start_ssl_viewer.sh`: like `../gtex-liver-topo-gnn/start_togl_fm_viewer.sh`, with `--slides out/viewer_slides.csv`,
    `--fields out/viewer` and `--port 8768`.
- [ ] **Step 1: Write the failing tests:**
  - `test_diagram_keys_and_shapes` on a synthetic graph: all keys are present, shapes are (n, k), and every finite
    H0 bar has death ≥ birth.
  - `test_h1_area_positive`: a synthetic ring (low f on a ring around a high-f centre) gives one H1 bar with area
    equal to the centre's tile count.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `export.py`. For comp-graph layers, rasterise with the comp grid's `rc` (one piece) at
  the same `sub` as the togl_render comp layers.
- [ ] **Step 4:** Run the tests. Expected: 2 passed.
- [ ] **Step 5:** Run `export.sbatch` (shortq, 8 CPUs, 32G, 4 h) with `sbatch --wait`. Start the viewer with
  `nohup setsid bash start_ssl_viewer.sh > logs/ssl_viewer.log 2>&1 &`, check that `/api/meta` answers on 8768,
  and run `share-port 8768` detached (as done for 8767).
- [ ] **Step 6: Commit** `feat(ssl): frozen diagrams and dev-slide viewer layers`. Then tell Simon the viewer is up,
  and continue without waiting: his naming of the filtrations is added to the report when it arrives.

### Task 8: Probe (first and only use of labels)

**Files:** Create `probe.py`, `test_probe.py` and `probe.sbatch`.

**Interfaces:**
- Consumes: diagrams, `survival.csv`, `TOPO/out/togl/splits.csv`, `TOPO/out/phase1/stats/stats_*.csv` (`comp_*`
  columns only), `TOPO/phase1_ordinal.csv` (stage, `Hardy Scale`), `togl_eval.paired` and `report.mae.paired`.
- Produces:
  - `topo_features(npz, surviving) -> dict`. Per surviving filtration j:
    - `h0_n`: the number of finite H0 bars with persistence > P0 and basin ≥ MIN_BASIN, per mm²;
    - `h0_largest`: the share of tiles in the largest component of the sublevel set at the median of F_j (union-find
      on `edge_index`);
    - `h1_n`: the number of H1 bars with persistence > P1 and area within H1_AREA_MM2, per mm²;
    - `h0_total`: total finite H0 persistence per mm².
  - `values_features(npz, surviving) -> dict`: the quantiles 0.1, 0.25, 0.5, 0.75 and 0.9 of F_j.
  - `composition_features(slide, graph) -> dict`:
    - the 14 `comp_*` shares;
    - for fm, also the mean of the 64 PCs and the tile proportions of the k-means clustering (KMEANS_K, fitted
      once on 300 random tiles per slide of `train_slides()` with seed FIT_SEED, saved to `out/probe/kmeans.npz`).
  - `ridge_oof(X: pd.DataFrame, y, splits, repeat) -> pd.DataFrame`: same as `togl_eval.ridge_oof` (stage-balanced
    weights, StandardScaler) but with `Ridge(alpha=PROBE_ALPHA)`.
  - `run_probe(run, seed) -> pd.DataFrame` with columns label, model, delta, lo, hi, metric, for these models:
    - C: composition + values;
    - T: C + topo;
    - comparisons: Spearman via `togl_eval.paired(T, C)` (primary) and ΔMAE via `report.mae.paired`, each against C;
    - labels: stage (502 slides), then Hardy as a secondary label, coded ventilator 0, fast violent 1, fast natural 2,
      intermediate 3, slow 4, Spearman only.
  - Writes `out/probe/probe.csv`, plus per-model out-of-fold predictions under `out/probe/preds/`.
- [ ] **Step 1: Write the failing tests:**
  - `test_features_label_free`: `topo_features`, `values_features` and `composition_features` take no label
    argument. Rebuilding them after shuffling the stage column of a fixture ordinal file gives identical frames.
  - `test_h0_largest_bounds`: the value lies in (0, 1]. A constant F gives 1.0.
  - `test_probe_identical_models_zero_delta`: with T = C, delta is 0 and the CI contains 0.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `probe.py`, with the CLI `probe.py run <run> <seed>`.
- [ ] **Step 4:** Run the tests. Expected: 3 passed.
- [ ] **Step 5:** Run `probe.sbatch` (shortq, 4 CPUs, 16G, 2 h, one task per run and seed) with `sbatch --wait`.
  Expected: `probe.csv` rows for every run.
- [ ] **Step 6: Commit** `feat(ssl): label probe against composition and values controls`.

### Task 9: Stability

**Files:** Create `stability.py` and `test_stability.py`.

**Interfaces:**
- Produces `match(Fa: np.ndarray, Fb: np.ndarray) -> tuple[np.ndarray, np.ndarray]`: the column assignment that
  maximises the summed Pearson correlation (`scipy.optimize.linear_sum_assignment` on −corr), with the matched
  correlations. `stability()` takes R1 seeds 0, 1 and 2 with surviving filtrations only, and F concatenated over the
  12 dev slides. It writes `out/stability.csv` (pair, j_a, j_b, corr) and `out/stability.json` with:
  - the median matched correlation;
  - `n_all_seeds`: the seed-0 filtrations matched with corr ≥ 0.7 in both other seeds.
- [ ] **Step 1: Write the failing test** `test_match_recovers_permutation`: with B = A[:, perm] + small noise,
  `match(A, B)` recovers `perm` and all correlations exceed 0.95.
- [ ] **Step 2:** Run it. Expected: FAIL.
- [ ] **Step 3:** Implement `stability.py`.
- [ ] **Step 4:** Run the test. Expected: PASS.
- [ ] **Step 5:** Run `stability.py` through `run_py.sbatch`. Expected: both outputs written.
- [ ] **Step 6: Commit** `feat(ssl): seed stability of learned filtrations`.

### Task 10: Report and docs

**Files:** Create `build_report.py`, `test_build_report.py` and `report.html` (built). Modify `README.md`, the
top-level `README.md` and `EXPERIMENTS.md`.

**Interfaces:**
- Consumes: every output above, and `report.parts` (`table`, `forest_svg`, `stamp_html`, `check_size`) imported from
  `TOPO`.
- Produces: `render(data: dict, stamp: dict) -> str`, and `stamp()`: the same contract as `parts.stamp`, but
  `git status --porcelain -- gtex-liver-ssl-filtrations gtex-liver-topo-gnn gtex-liver-viewer`, excluding
  `gtex-liver-ssl-filtrations/report.html` and `report.html.tmp`.

  Sections, in order:
  1. question and design (link to the spec);
  2. the null gate table;
  3. the fit check;
  4. surviving filtrations per run, with viewer links (port 8768) and Simon's names if given, otherwise
     "not yet reviewed";
  5. the probe forest plots for stage and Hardy;
  6. stability;
  7. what failed or was skipped;
  8. how to rebuild.

  Every number is read from the CSV and JSON outputs; none is typed.
- [ ] **Step 1: Write the failing tests:**
  - `test_sections_present` (headings 1 to 8 are present);
  - `test_numbers_from_data`: changing the fit AUROC in the input dict changes the rendered `<td class="num">` cell;
  - `test_failed_gate_rendered`: a `None` selection renders "did not pass", with no probe section content;
  - `test_stamp_ignores_own_report`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `build_report.py`. Write through `.tmp` and `check_size`.
- [ ] **Step 4:** Run the tests. Expected: 4 passed.
- [ ] **Step 5:** Commit the code. Build `report.html` from a clean tree with `run_py.sbatch build_report.py`, and
  check that the stamp is not dirty. Write the study README (question, runs, results in 3 to 5 lines, rebuild
  commands, viewer), add one row each to the top-level README and `EXPERIMENTS.md`, and commit the report and docs
  together: `docs(ssl): report and experiment index`.

---

## Self-review notes

- Spec coverage:
  - runs table: Tasks 5 and 6;
  - pointwise and 1-layer GIN variants: Task 4;
  - nulls 1 and 2, and the edge rule: Task 2;
  - null 3: stop point (spec fallback; needs Simon);
  - gate: Task 3;
  - fit stop/go: Task 5;
  - looking: Task 7;
  - probe with fm composition control: Task 8;
  - stability: Task 9;
  - outputs and docs: Task 10.
- Relative PH, other tissues and fine-tuning are not built, per the spec's non-goals.
