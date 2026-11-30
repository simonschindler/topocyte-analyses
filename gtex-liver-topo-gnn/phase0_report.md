# Phase 0: review session and reconnaissance (2026-11-27)

Status: review session running; reconnaissance done. **Waiting for (a) the reviewed table and (b) approval of the plan in section 4.**

## 1. Review session (prompt 3.1)

- Viewer: `gtex-liver-viewer/serve.py` in `--tissues` mode on the cluster liver object, with the H&E from
  `/nobackup/lab_rendeiro/projects/histopath/data/gtex/svs`, plus a new `--review CSV` option. With that option the
  slide list holds only the rows with a `review_order`, in that order, labelled `#n · slide`. The box under the list
  gives `Review #n of 65`, the review group, the draft stage and subtype, the donor, the Hardy scale and the GTEx notes.
  It shows the plain H&E and the existing HistoPLUS cell-type points (toggle them in the legend) and no new feature.
  The change is uncommitted: `serve.py`, `static/app.js`, and one new test in `test_tissues.py`. 107 tests pass.
- Command: `serve.py --tissues .../gtex_tissues/liver --wsi-dir .../histopath/data/gtex/svs --review ../gtex-liver-topo-gnn/liver_cohort_review.csv --port 8765`
  (log: `logs/review_viewer.log`). Laptop: `ssh -N -L 8765:/tmp/agent-sschindler/gtex-liver-topo-gnn/web/8765.sock d001.int.cemm.at`, then http://127.0.0.1:8765/.
- Printable list in the same order, with blank columns for your calls: `review_queue.md`.
- Missing data in the queue: **#52 GTEX-1I1HK-1126** and **#64 GTEX-S7PM-1126** have no HistoPLUS cells, so the
  viewer cannot open them. Both have an `.svs` file. Every other queue slide has its H&E and its cells.

## 2. Reconnaissance (prompt 3.2)

### 2.1 Coverage of the 610 cohort slides

| data | slides | where |
|---|---|---|
| HistoPLUS cells | 597 | `topocyte_data/gtex_tissues/liver/gtex_liver_cells.h5ad` (597 slides, 126,691,899 cells, built 2026-11-26) |
| H&E `.svs` | 597 of the 597 with cells | `histopath/data/gtex/svs` |
| tile polygons + embeddings (Virchow2 2560, H0-mini 1536, CONCH 512, PLIP 512, OmiCLIP 768) | 602–603 | `histopath/processed/histopathology/datasets_pq_h5ad/<slide>/` |
| tile graphs, Virchow2, 4-neighbour mesh | 602 | `GNN-for-tissue-clocks/data/processed/mesh_graphs_virchow2{,_1280}/` |
| UNI tile features + coordinates (224 px) | 603 | `histopath/data/gtex/features/uni/224px/<slide>.hf-hub:MahmoodLab-uni.npz` |
| UNI graphs that Shreshta's training reads (`data/gtex_graphs/*.hf-hub:MahmoodLab-uni.pt`) | **0, folder missing** | — |

- Cells per slide: median 194k (IQR 156k–252k), range 29k–725k.
- Tissue area per slide: median 107 mm² (IQR 89–132), range 19–264, from the histopath tissue polygons. The
  occupied 50 µm bins of the cells give a median of 101 mm².
- Tissue pieces per slide: median 2, range 1–8.
- Per-slide table: `recon/out/cells_per_slide.csv`, with cells, both area estimates and the counts of the 14 types.

### 2.2 HistoPLUS classes, draft stage 4 (n = 50) against clean stage-0 controls (n = 426 with cells)

Median % of a slide's cells (IQR):

| type | stage 4 | stage 0 clean |
|---|---|---|
| Epithelial | 31.7 (20.7–45.5) | 63.1 (57.4–68.5) |
| Cancer cell | 12.3 (9.2–18.4) | 12.2 (9.2–16.9) |
| Fibroblasts | 20.7 (13.4–26.5) | 11.9 (9.9–14.6) |
| Apoptotic Body | 15.2 (10.3–21.0) | 4.3 (3.1–6.3) |
| Lymphocytes | 7.5 (3.3–11.1) | 1.3 (0.9–2.0) |
| Muscle Cell | 2.7 (1.5–4.2) | 1.0 (0.7–1.4) |
| Neutrophils | 1.1 | 1.8 |
| Macrophages | 0.8 | 1.5 |
| Endothelial Cell | 0.3 | 0.2 |
| Plasmocytes, Eosinophils, Red blood cell | < 0.3 | < 0.2 |
| Minor Stromal Cell, Mitotic Figures | 0.00 | 0.00 |

**Proposed stromal / scar proxy (for approval):**

- **Stromal proxy:** Fibroblasts + Muscle Cell + Endothelial Cell. This is the cell-type study's "stromal" class;
  Minor Stromal Cell is empty. Fibroblasts and muscle cells (myofibroblasts and vessel walls in the septa) roughly
  double in stage 4.
- **Parenchyma:** Epithelial + Cancer cell. In normal liver HistoPLUS calls about 12% of the cells "Cancer cell",
  almost certainly hepatocytes, and that share does not change with stage.
- **In neither group:** immune cells and Apoptotic Body. They stay in the denominator, all cells, as the prompt
  defines the field.
- **Sensitivity variant, fixed now:** stromal + Lymphocytes. Lymphocytes rise about 6× and sit in inflamed septa.
- **Caveat:** Apoptotic Body rises 4% → 15%. That is probably misclassified nuclei, ductular reaction or pyknotic
  hepatocytes in scar. It is not an obvious scar or parenchyma call.
- **Caveat:** Fibroblasts are already 12% in normal liver, likely stellate and sinusoidal nuclei. The stromal
  fraction therefore has a substantial floor in parenchyma.

### 2.3 Viewer

- **Per-cell features:** binary blobs `[n u32][n f32 value][n u8 bin]`. The threshold slider hides cells on the GPU
  by bin and value. The class curves (CDF) are computed in the browser.
- **No raster or tile layer exists** besides the H&E DeepZoom tiles. The smallest addition is one endpoint returning
  a colour-mapped PNG of the grid over the slide's level-0 extent, plus about 10 lines of
  `viewer.addTiledImage(...)` in `app.js`. For a slider over a raster, the grid values could also be sent as a
  value blob.
- **Liver cohort mode cannot run here:** it needs `/Users/simon/...` and the pathology study's `density.npz`. In
  `--tissues` mode the 10-NN density slider, the pathology groups and the liver colocalization are off.

### 2.4 Betti-curve fPCA pipeline and topocyte cell features

- **Prior outputs:** none of the per-slide or per-cell outputs of the earlier studies is on the cluster (`density.npz`,
  `slice_K.npz`, `spaces.npz`, `composition.npz`, the class-curve `gram.npz`, the e-means labels). They are on Simon's
  Mac and are gitignored. The scripts hardcode `/Users/simon/...` paths. **Every baseline has to be recomputed**,
  unless Simon copies those files over.
- **Alpha filtration:** `tc.ph.compute_persistent_homology(cloud, filtration="alpha", max_dim=1)`, GUDHI
  AlphaComplex, squared radii in px².
- **Density slices:** cohort 10-NN density deciles, k = 10, 0.4942 µm/px.
- **Betti curves:** exact, no grid.
- **fPCA:** `tc.ph.FPCA(n_components=9)`, ARPACK, h0/h1 × none/cosine.
- **The fPCA bases were fitted on all 594 slides**, the old holdout included.
- **topocyte commits:** `bd1d5c0` for the pathology and cell-type studies, `18e3aa5` (the current HEAD) for class
  curves and chromatic. The cell-type scripts refuse to run on HEAD.
- **Cell features:** 10-NN density, homotypic fraction and excess, local entropy, KL divergence and colocalization
  excess are not in the topocyte package. They are viewer functions (`serve.py`, `local_colocalization.py`):
  k = 15 by default, by type or by class, computed per slide on request and never stored. They can be reused as
  library calls.
- **The old holdout** is the cell-type study's 118-slide holdout (`gtex-liver-celltype-slices/results/holdout.csv`).
  It has already been scored twice. **13 of the 65 queue slides and 11 of the 50 draft stage-4 slides are in it.**

### 2.5 Compute and W&B

- **CPU partitions:** develop (1 h), tinyq (2 h), shortq (12 h), mediumq (2 d), longq; nodes have 48 cores and
  about 1.5 TB RAM.
- **GPU partition:** 3 days. Nodes have L4s, 2× H100 PCIe (4 nodes) or 4× H100 HGX (1 node).
- **Recon job:** 4 CPUs, 76 s for all 126.7M cells.
- **W&B:** a compute node (d004) reaches `forge.coreweave.com` (HTTP 200) through the proxy. Logging needs an API
  key in the job environment. None is set up yet: how do you want it provided?
- **Study venv:** `gtex-liver-topo-gnn/.venv` (Python 3.13, `requirements.txt`; gudhi, geopandas, statsmodels,
  wandb, torch CPU, torch_geometric).
- **Viewer venv:** rebuilt at `gtex-liver-chromatic-domains/.venv` from its pinned requirements.

## 3. Where the prompt does not match what I found

1. **"Tile embeddings and tile adjacency graphs: `datasets_pq_h5ad`"**
   - That folder holds tile polygons (`tiles.gpd`, 226 px ≈ 112 µm tiles, about 14k per slide) and embeddings
     (Virchow2, H0-mini, CONCH, PLIP, OmiCLIP). It has no adjacency graphs and no UNI.
   - The graphs are built from it by `GNN-for-tissue-clocks/src/build_gtex_mesh_graphs.py` (4-neighbour mesh).
     Virchow2 graphs exist for 602 slides.
2. **Shreshta's GAT result runs on UNI graphs (`data/gtex_graphs/*.hf-hub:MahmoodLab-uni.pt`), and those files are
   missing.**
   - The only UNI graphs present are `data/py_graph_64/*.uni.pt` for 287 liver slides. They are 64 px tiles with as
     many edges as nodes (181,870 each on GTEX-13NYS-1226), which does not look like a mesh.
   - Reproducing the result means either finding the original graphs or rebuilding them from the UNI 224 px
     features (603 slides). This matters only in Phase 2.
3. **Cell object and cohort counts**
   - The cluster object has 597 slides and 126.69M cells; the earlier studies used 594 slides and 126.22M cells.
     The objects are different builds, so earlier per-cell numbers cannot be joined row-wise.
   - 13 of the 610 cohort slides have no cells, 2 of them in the review queue.
   - Clean controls: 435 in the table, 426 with cells.
4. **"Existing topocyte summary features" and "Betti-curve fPCA scores" as baselines (4.4)**
   - Nothing precomputed is on the cluster. Recomputing them means alpha PH at 10 density slices on 597 slides,
     a few CPU-hours.
   - The fPCA basis should be refitted. Either fit it on all slides, as before (unsupervised, but test slides
     included), or fit it within folds, as the class-curve study did.
   - **Decision needed.** I propose refitting within folds.
5. **The old 118-slide holdout overlaps the new groups** (11 of 50 stage-4 slides). The prompt does not mention it.
   - Phase 1 has no holdout of its own: the 12-slide development set plus all-slide tests.
   - **Decision needed.** Either ignore the old holdout for this study, or keep it untouched for a later
     confirmatory use. I propose ignoring it in Phase 1, since its value as a blind set is already spent. I will
     report the overlap.
6. **Stromal proxy:** HistoPLUS has no scar or collagen class. The proxy rests on Fibroblasts and Muscle Cell, which
   already make up about 12% of normal-liver cells (2.2).
7. **The `<<GPU-hour budget>>` placeholder (section 9) is still unfilled.** It is not needed before Phase 2.
8. **"Up to 1 million cells per slide":** the maximum is 725k. Not a problem.
9. **W&B project URL:** reachable, but I have no API key (2.5).

## 4. Plan for Phase 1 (after the reviewed table and approval)

1. **Groups and matching** (`groups.py`)
   - Apply the exclusions and build the groups exactly as in prompt 4.1.
   - Match controls 2:1 or more on Hardy scale, sex and age bracket (exact, greedy, fixed seed), and write the
     result to disk.
   - Draw the 6 + 6 development set with a fixed seed.
   - Send you the control list before any test runs.
2. **Field** (`field.py`)
   - Per tissue piece: mask from cell density, 50 µm grid, Gaussian-smoothed stromal and total counts, stromal
     fraction, and the total-density field.
   - Fix the bin size and bandwidth on the development set only, and log the choice.
3. **Persistence** (`persistence.py`)
   - GUDHI cubical: H1 of the superlevel sets and H0 of the sublevel sets, as a duality check.
   - Record birth and death locations, a boundary-touching flag and the enclosed regions.
   - Compute the primary statistic plus the secondary statistics.
   - Unit tests on synthetic rings and lattices.
4. **Baselines** (`baselines.py`)
   - Global stromal fraction, density, composition, Moran's I, fixed-threshold morphometry and the viewer's cell
     features (slide summaries).
   - Betti-curve fPCA recomputed with topocyte, pinned to one commit.
5. **Tests 1–8** (`tests_phase1.py`), with bootstrap confidence intervals.
   - Nulls: 100 label shuffles and 100 phase-randomised surrogates per slide, run as a Slurm array on CPU.
   - Go/no-go exactly as in 4.7.
6. **Viewer raster layer and contact sheet** (4.6)
   - Built only after the tests, for the 25 slides.
7. **W&B** (offline with sync, hashed ids) and a report (`build_report.py`).

Nothing in Phase 1 is computed before the reviewed table arrives.
