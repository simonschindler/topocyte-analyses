# Self-supervised filtration learning on liver: a shallow pass

Date: 2026-12-02. Status: approved by Simon ("go", 2026-12-02); closed by Simon 2026-12-02 at the null-validity gate (no null passed; result in `gtex-liver-ssl-filtrations/RESULT.md`).

## Intent

Clustering tile or cell embeddings into "microenvironments" is established; how those microenvironments are
*arranged* in tissue (connected network or scattered islands, which one encloses which) has received little attention.
Persistent homology quantifies arrangement, but only of a filtration function someone chose. Simon's idea: learn the
filtrations with Graph Filtration Learning (GFL) under a self-supervised objective, so the data decides which functions
reveal organisation, instead of fixing k clusters and distances to their centroids.

The long-run goal is one shared vocabulary of microenvironments and their topology across all 40 GTEx tissues
(about 25,700 slides). This document covers only a **shallow liver-only pass** to see whether the idea leads anywhere
before investing in the cross-tissue version.

## Goals

1. Train GFL filtrations on liver without labels, with an objective that can only be met through *arrangement*.
2. See whether the filtrations that survive correspond to recognisable liver structures (portal tracts, central veins,
   septa, steatotic zones), shown as viewer layers.
3. Test whether frozen persistence features from these filtrations carry stage information beyond composition, using
   the same matched-baseline design as the Phase 2 reports.
4. Find out whether the filtrations are stable across training seeds.

## Non-goals (this pass)

- Other tissues and the shared cross-tissue vocabulary, including how to keep tissue identity from dominating
  (discussed: subtracting per-tissue means would also remove the biology to be compared; the preferred later route is an
  objective that makes tissue useless, e.g. contrasting only within a tissue).
- Relative persistent homology (relative to the tissue boundary, or to another filtration). Planned as the next step if
  this pass shows anything; left out here to change one thing at a time. Loops around tissue gaps stay ignored as in
  `togl_persistence.h1_pairs`.
- Supervised fine-tuning, hyperparameter tuning on labels, a new stage predictor.
- Cell-level graphs.

## Anti-goals (would make this a failure even if it runs)

- Filtrations that separate real from null slides through a trivial cue (smoothness, block seams, value distribution)
  rather than arrangement. The null-validity gate below exists for this.
- Any use of stage labels before the probe step: no label may influence the null, the objective, K, or training.
- Reporting a positive probe without the composition-only and values-only controls.

## Constraints (inherited)

- Compute through Slurm only (sbatch; at most 8 CPUs, 64G, 100 array tasks; scripts inside the work directory). Ask
  Simon before anything over 100 GPU-hours; this pass is expected to need well under 20.
- No exact ages anywhere; W&B gets hashed slide ids or aggregates only; per-slide tables stay on the cluster.
- Do not modify existing outputs of `gtex-liver-topo-gnn`, Shreshta's repo, or raw data; reuse code by import.
- Never push without Simon reviewing the file list.

## Data

- **Graphs.** Primary: the "fm" tile graph (112 µm tiles, 4-neighbour planar lattice per tissue piece, Virchow2
  embeddings reduced to 64 PCs; `togl_fm_graphs.py`, `out/togl_fm/graphs`, with `edge_index8` and `border` for H1).
  Secondary: the "comp" graph (100 µm grid, 14 smoothed cell-type shares + log density; `out/togl/graphs`).
  *Call:* fm is primary because Virchow2 is the only embedding shared by all 40 tissues (cell-type sets differ per
  tissue), so it is the one the long-run version would use; comp is kept because its filtrations are directly
  interpretable by cell type.
- **Slides.** Training (label-free): the 502 benchmark slides plus the 12 dev-set slides (graphs to be built for the
  dev slides with the existing builders). Looking: the 12 dev slides only, so that inspecting maps cannot steer the
  evaluation. Probe evaluation: the 502 slides with the existing splits (`out/togl/splits.csv`, 3 repeats x 5 folds).
- **Labels (probe only).** Fibrosis stage (0, 1, 2, 4); Hardy category as secondary. No age.

## Runs (scope of the shallow pass)

| Run | Graph | Variant | Seeds | Purpose |
|---|---|---|---|---|
| R1 (primary) | fm | pointwise | 3 | viewer, probe, stability |
| R2 | fm | one GIN layer (4-neighbour) + its `gfl_values` control | 1 | does message passing add anything topological |
| R3 | comp | pointwise | 1 | interpretable-by-cell-type check |
| F (fit check) | fm | pointwise | 1 seed, 5 folds | held-out real-vs-null AUROC only |

- **Training set of R1 to R3:** each is one model per seed, trained once on all 514 slides (502 + dev), label-free.
  That is transductive in the same way as the existing PCA (no labels, test slides seen unlabelled); the probe reads
  these frozen models. *Call:* retraining inside each of the 15 probe folds would multiply runs by 15 for a
  label-free step.
- **F** exists only to measure self-supervised generalisation: 5 models on a slide-level 5-fold split (fixed seed,
  independent of the stage splits), each scored on its held-out fifth.
- **Null gate per graph.** If comp fails the gate, R3 is dropped and reported; the study continues on fm. If fm fails,
  the study stops.
- Roughly 15 training runs in total.

## Approach (chosen: A, arrangement against a null)

Considered:

- **A. Arrangement against a null (chosen).** Filtrations are trained so their persistence diagrams separate a real
  slide from the same tiles rearranged. A rearrangement keeps composition exactly, so only arrangement can separate
  them; this is the question itself, with the Phase 2 values control built in.
- **B. Contrastive consistency across crops.** Standard and stable, but the cheapest way to tell slides apart is stain,
  tissue amount or autolysis; nothing pushes toward arrangement. Possible later auxiliary loss.
- **C. Masked prediction from persistence features.** Dropped: a diagram summarises a region and is a poor carrier for
  tile-level reconstruction, so information would route around the topology.

### Model

`gfl_model.GFLNet` machinery: K learned vertex filtrations, lower-star H0 (union-find) and H1 (duality on the
lattice, `h1_pairs`), vectorised by rational-hat elements, sums normalised per 100 nodes.

- **Primary variant: pointwise filtrations** (no GIN layers; f = MLP of each tile's own features). Then a real slide
  and its null have *identical multisets of filtration values*, so any separation is topological by construction.
- **Secondary variant: one GIN layer** on the 4-neighbour lattice (up, down, left, right; symmetrised `edge_index`),
  so each tile sees only itself and its direct neighbours. Simon (2026-12-02): three layers smooth information over
  too many tiles (radius 3, about 25 tiles). The 8-neighbour edges (`edge_index8`) are used only inside the H1
  duality computation, never for message passing. Message passing makes value distributions differ between
  real and null, so this variant needs the `gfl_values` control trained on the same objective; the topological claim
  holds only where it beats that control.
- **K and pruning.** K = 16 filtrations, with a decorrelation penalty on per-tile filtration values (off-diagonal
  covariance, as in VICReg) so redundant filtrations collapse. Reported outcome: the number of filtrations whose
  per-tile variance and contribution to the discriminator stay above a threshold fixed before training.
- **Objective.** Per slide, a real graph and one freshly drawn null graph per step; a small head on the vectorised
  diagrams outputs real vs null; binary cross-entropy plus the decorrelation penalty.

### The null (the core of the work)

Requirements: preserve composition exactly; preserve local autocorrelation (real tissue is smooth from tile to tile,
and a full shuffle would be detected by smoothness alone); leave no artificial cues (seams).

Candidates, compared in a pilot before any filtration training:

1. **Block permutation**: tile contents moved in b x b blocks among block positions inside the tissue mask, with random
   block offsets and rotations per draw; several b (e.g. 3, 6, 12 tiles, i.e. about 0.3 to 1.3 mm). Destroys arrangement
   above the block scale. Risk: seams along block edges.
2. **Region swap**: the slide is split into regions grown from random seeds to about b^2 tiles each, and regions of
   similar size and shape exchange contents. Fewer straight seams, harder to implement on irregular masks.
3. **Multichannel phase randomisation** (amplitude-adjusted, shared phases across channels): preserves each channel's
   spatial autocorrelation and the marginal distributions without seams, but not the exact multiset of tile vectors
   (weakens the pointwise argument) and needs care on irregular masks.

**Null 1 at the tissue edge (decided).** Only whole b x b blocks lying entirely inside one tissue piece's mask are
permuted, among themselves (across pieces of the same slide is allowed). Tiles outside whole blocks stay in place.
Composition stays exact (unmoved tiles keep their values), so the pointwise argument holds. The border arrangement
that stays is identical in real and null, so it cannot separate them; it only dilutes the signal. Report the share
of tiles permuted per slide and b; a slide where less than 50% of tiles fall in whole blocks is excluded from
training for that b.

**Order of preference among nulls.** Exact-composition nulls (1, 2) are preferred over 3. Among passing exact nulls,
take the smallest scale. Null 3 is used only if neither 1 nor 2 passes. In that case the pointwise variant loses its
by-construction argument, and the `gfl_values` control is trained on the same objective for R1 too.

**Null-validity gate, fixed before training.** For each candidate null, train a logistic regression on simple
non-topological statistics (mean neighbour feature distance, Moran's I per PC, a seam statistic along block edges,
per-channel means and variances) to separate real from null, on the 502 training slides with 5-fold CV. A null passes
if this baseline's AUROC is at most 0.60. Among passing nulls, use the one with the smallest block or region scale
(it leaves the most arrangement to learn); report all. If none passes, stop and report.

The block scale sets which arrangement can be learned: structures larger than b are destroyed, smaller ones are kept.
Liver lobules are roughly 1 to 1.5 mm (9 to 13 tiles), so b below that targets lobular organisation (portal and central
alternation), and b above it targets septal networks.

## Evaluation

1. **Null gate** as above (before any filtration training).
2. **Self-supervised fit.** Real-vs-null AUROC on held-out training slides (slide-level 5-fold split, label-free).
   **Stop/go, fixed in the config before training:** the lower bound of the 95% bootstrap CI (over held-out slides)
   of run F's AUROC must exceed 0.60. If it does not, the study reports a failed fit. The dev-slide viewer layers are
   still exported, as a diagnostic, but the probe and stability steps do not run.
3. **Looking.** Each surviving filtration exported as a viewer layer for the 12 dev slides (existing field export path
   of the viewer, port 8766 conventions), with H1 representative regions where available. Simon reviews and names
   what he sees; unnamed filtrations are reported as such.
4. **Probe (the only use of labels).** Frozen per-slide diagram vectors, reduced to a few summaries per filtration
   fixed before looking at stage (number of H0 bars above a persistence threshold, largest-component share, number
   of H1 regions per mm2 within an area range, total persistence), into a ridge regression on stage with the existing
   splits. Controls, same ridge and splits: (a) slide-level composition: the 14 cell-type shares, plus for fm what the
   null preserves, namely the mean of the 64 PCs and the proportions of the slide's tiles in unsupervised k-means
   clusters (k = 16, fitted on the same tile sample as the PCA); both together, so the control is the stricter one, (b) the same filtrations'
   value distributions without connectivity (values-only vectorisation), (c) (a)+(b). Primary: paired difference in
   out-of-fold Spearman, topology+(c) minus (c), 95% bootstrap CI over slides (2000 draws), averaged over repeats, as
   in the Phase 2 reports; MAE as secondary. Hardy category as secondary label.
5. **Stability.** Three training seeds; filtrations matched across seeds by per-tile correlation (Hungarian
   assignment on the dev slides); report the median matched correlation and how many survive in all seeds.

## Outputs

A new study folder `gtex-liver-ssl-filtrations/` with its own README, sbatch scripts, tests, and a self-contained HTML
report built like the existing reports (stamped commit, clean-tree check); viewer layers for the dev slides; one row in
`EXPERIMENTS.md` and the top-level README. Reported results include failures (a null that does not pass, filtrations
that look like nothing, a probe that does not beat its controls).

## Left to the builder

Learning rate, epochs, batch composition, the decorrelation weight, the survival threshold (fixed before training and
written in the config), the exact seam statistic, the implementation of nulls 2 and 3, and how the pointwise variant
is wired into GFLNet (flag or subclass), provided the existing GFL tests still pass.

## Calls made in this document (for Simon to check)

- fm graph primary, comp secondary.
- Pointwise filtrations as the primary variant, GIN as secondary with its values control.
- K = 16 with decorrelation pruning.
- Null-gate threshold AUROC <= 0.60 and the rule "smallest passing scale".
- Dev slides for looking, 502 for evaluation; training uses 502 + dev, label-free.
- Relative persistent homology deferred to the next step.
- Scope: one primary run (fm, pointwise, 3 seeds); GIN and comp one seed each; a 5-fold fit-check run; about 15
  trainings.
- Frozen models trained once on all 514 slides, label-free (transductive like the PCA), no retraining per probe fold.
- Null 1 permutes only whole blocks inside the tissue; edge tiles stay; exact nulls preferred over phase
  randomisation.
- Stop/go after the fit check: lower CI bound of held-out AUROC above 0.60.
- The fm composition control combines cell-type shares, mean PCs and tile-cluster proportions (the stricter choice).
  The clusters there serve only as a control, not as the microdomains.
