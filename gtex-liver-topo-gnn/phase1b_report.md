# Phase 1b: collagen-sensitive field from precomputed VLM tile scores: NO-GO (both versions)

Date: 2026-11-27. Settings fixed before testing in `phase1b_config.py`. Code: `vlm_fields.py`, `phase1b.py`.
Raw numbers: `out/phase1b/results.json`.

## Setup
- **Field:** OmiCLIP similarity of each 226 px (112 µm) tile to six scar prompts, averaged (`Hepatic fibrosis`,
  `Portal tract fibrosis`, `Fibrosis`, `Dense connective tissue`, `Extracellular matrix`, `Stromal fibrosis`). The scores
  are the histopath pipeline's own; no model was run.
- **Who chose it:** the agent, on the dev set, before any persistence was computed (Simon was away). Reasons are in
  `phase1b_config.py`.
- **Two versions, each with its own go/no-go:** raw scores, unsmoothed; and per-slide rank-normalised scores, smoothed
  by 1 tile, so that the field carries arrangement only. The smoothing was chosen on the dev set by rule.
- **Everything else as in Phase 1:** groups (38 nodular, 76 matched controls), dev set, tests, go/no-go readings, IAAFT.
  Test 3 shuffles tile scores within each tissue piece, since there are no cell labels.

## Results

| Test | Raw | Rank-normalised |
|---|---|---|
| 1 Detection AUROC (95% CI) | 0.66 (0.55–0.77): fail | 0.42 (0.31–0.52): fail, lower in nodular slides |
| Best baseline | composition vector 0.98; the VLM field's own Moran's I 0.94 | same |
| 2 Beyond composition | ΔCV AUROC −0.008, LRT p = 0.12: fail | Δ −0.002, p = 0.87: fail |
| 3 Tile-shuffle null (nodular / control above 95th percentile) | 0% / 0%: fail | 3% / 1%: fail |
| 4 IAAFT null | 100% / 82%: fail (controls exceed too) | 13% / 0%: fail |
| 6 Dose-response | medians not monotone; adjusted p = 0.055: fail | no trend: fail |
| 7 Smoothing 0 / 1 / 2 tiles, AUROC | primary 0.66 / 0.80 / 0.87; secondary 0.47 / 0.82 / 0.90 | primary 0.13 / 0.42 / 0.73 |

The duality check now agrees: Spearman 0.999 (raw) and 0.997 (rank).

## Reading
- The VLM scar score does see fibrosis. Its slide mean gives AUROC 0.86, and its spatial clustering (Moran's I) gives
  0.94.
- Its ring persistence does not see fibrosis. Raw, it detects nodular slides worse than the Phase 1 cell field (0.66 vs
  0.81). With the amount of scar removed by rank normalisation, nodular slides have *less* ring persistence than
  controls.
- The unsmoothed tile field is rough, so total persistence mostly sums small loops. Shuffled tiles produce even more of
  them (test 3), and IAAFT surrogates fewer, for controls as well as nodular slides (test 4).
- Exploratory: smoothing by 2 tiles raises the raw AUROC to 0.87–0.90. That is still below the composition and
  neighbourhood baselines (0.94–0.98), so it would not pass test 1 either.
- **Conclusion:** neither the cell-derived field (Phase 1) nor this collagen-sensitive VLM field yields a ring structure
  that tells nodular cirrhosis apart beyond composition. Local composition features are already close to perfect on
  this task.

## A fix found on the way
- The duality check had a bug. An empty pocket inside the tissue added one very long H0 bar, the dual of the "capped"
  H1 ring around the pocket, which the H1 side already leaves out.
- After the fix, Phase 1's check gives Spearman 1.00 and median ratio 1.00 (`out/phase1/dual/`). Phase 1 masks had small
  pockets filled, so its earlier 0.94 was only mildly affected.
- No primary statistic or test result changed.

## Caveats
- This is a second attempt on the same cohort.
- The prompts are generic, not liver-specific.
- At 112 µm, a tile is wider than a thin septum.
