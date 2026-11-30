# Phase 1: positive control (cubical persistence of a scar-proxy field): NO-GO

Date: 2026-11-27. Settings fixed before testing in `phase1_config.py`. Code: `phase1_run.py`, `phase1_alpha.py`, `phase1_tests.py`.
Raw numbers: `out/phase1/results.json`. Per-slide tables are in `out/phase1/`, on the cluster only.

## Setup

| Item | Value |
|---|---|
| Field | stromal + immune fraction (Fibroblasts, Muscle, Endothelial, Minor Stromal + Lymphocytes, Neutrophils, Macrophages, Plasmocytes, Eosinophils) / all cells |
| Grid | 50 µm bins, Gaussian σ = 100 µm, density-based tissue mask; σ was chosen on the 6 + 6 development set |
| Primary statistic | total finite H1 persistence of the superlevel sets per mm² of tissue (as in the prompt) |
| Secondary statistic | H1 classes with persistence ≥ 0.1, per mm² |
| Groups | 38 nodular (reviewed stage 4, include_primary yes); 76 controls matched 2:1 (Hardy scale exact; 57 of 76 exact on sex and age bracket too); 4 non-nodular fibrosis; ordinal series 0 (418 clean), 1 (26), 2 (20), 4 (38) |
| Nulls | 100 label shuffles; 100 IAAFT surrogates (the test-4 null Simon chose); 100 plain phase-randomised surrogates, reported alongside |
| Development set | the 12 dev slides take no part in any test |

## Results (go/no-go readings fixed in `phase1_config.py` before the run)

| Test | Result | Criterion | Pass |
|---|---|---|---|
| 1 Detection | AUROC 0.81 (95% CI 0.70–0.91) | CI excludes 0.5 **and** ≥ best single baseline: composition vector, CV AUROC 0.98 | **no** |
| 2 Beyond composition | CV AUROC 0.948 → 0.946 (Δ −0.002); LRT p = 0.99 (with age bracket: p = 0.78) | Δ > 0 and p < 0.01 | **no** |
| 3 Label-shuffle null | above the 95th percentile in 74% of nodular, 8% of control slides | ≥ ⅔ of nodular, control rate ≤ half of that | yes |
| 4 IAAFT null | above the 95th percentile in 0% of nodular, 0% of control slides (plain phase null: 0% and 0%) | as in test 3 | **no** |
| 5 Specificity (descriptive) | median 0.116 nodular vs 0.059 non-nodular (n = 4); after adjusting for global S∪I share, 0.001 vs −0.000 | none (contrast group pending the stage-3 recheck) | n/a |
| 6 Dose-response | stage medians rise: 0.063, 0.068, 0.072, 0.116 (JT p < 0.001; Spearman ρ 0.29). Adjusted for S∪I share and Hardy scale: ρ = −0.11, p = 0.99 | raw and adjusted trend, medians non-decreasing | **no** |
| 7 Persistence vs fixed threshold | Test 1 AUROC: fixed-threshold islands 0.91 vs primary 0.81. Test 6 ρ: 0.37 vs 0.29. Under σ ±50%, the primary moves from 0.62 to 0.89; islands stay at 0.89–0.91 | descriptive | the threshold count beats persistence |
| 8 Negative control (density field) | Test 1 AUROC 0.82, about the same as the primary. Test 2: LRT p = 0.50 | descriptive | the primary does no better than the density field |

Duality check: superlevel H1 and sublevel H0 totals agree across 585 slides (Spearman 0.94, median ratio 1.00).

Baselines, test 1 AUROC (all higher than the primary):

| Baseline | AUROC |
|---|---|
| Global S∪I share | 0.88 |
| Moran's I | 0.86 |
| Neighbourhood KL divergence | 0.96 |
| Neighbourhood homotypic excess | 0.94 |
| Composition vector (CV) | 0.98 |
| Betti-curve fPCA, fitted within folds | 0.94–0.95 |

The secondary statistic (AUROC 0.94) also falls below the best baseline, so Phase 1 would fail even if the secondary statistic had been primary.

## Why it failed

1. **The primary statistic mostly measures how much stroma and immune infiltrate there is, not how it is arranged.**
   - Across all 585 slides it correlates with the global S∪I share at Spearman 0.84.
   - Adjusting for that share removes the dose-response (test 6), and the statistic adds nothing to a composition model (test 2).
   - Total persistence sums many low-persistence classes, and their number and height scale with the field's overall level and variance.
2. **The rings are no more than the field's spatial autocorrelation and value distribution would produce (test 4).**
   - Nodular slides do exceed the label-shuffle null (test 3), so the stroma is spatially clustered.
   - But IAAFT surrogates, which keep the power spectrum and the exact values, produce as many persistent rings as the real fields (exploratory: nodular observed/null median 0.91 for the ≥ 0.1 count; 21% of nodular slides above the 95th percentile).
   - For total persistence the real fields score below their surrogates (ratio 0.64). Part of this is likely an artefact: IAAFT's rank remapping adds fine-scale roughness to a smoothed field, which creates small classes. This is exploratory and changes nothing about the pre-registered result.
3. **The proxy.**
   - HistoPLUS has no collagen class. Scar is seen only through the cells inside it, and dense scar has few nuclei.
   - The field reproduces how much fibrosis there is (global S∪I share alone: AUROC 0.88), but its ring structure is noisy.
   - One pathology note itself asks for a trichrome stain. A collagen-sensitive channel (trichrome, Sirius red, or an H&E stain-deconvolution / texture feature) may be needed before topology can add anything.
4. **Tissue size is probably not the limit.**
   - Rings with persistence ≥ 0.1 enclose a median of 0.33 mm² in nodular slides, about 0.65 mm across.
   - Pieces are around 50–60 mm² each, and 37 of 38 nodular slides hold at least one complete nodule.
   - The nodules that fit are found; they are just not more ring-like than spatially correlated noise.
5. **Simple per-cell neighbourhood and composition features already separate the groups almost perfectly** (AUROC 0.94–0.98). A topological statistic would have to beat a very high bar on this task.

## Not done, or open

- **Visual check (prompt 4.6):** the contact sheet of 10 nodular, 5 non-nodular and 10 control slides is not made yet. It cannot change a no-go, but it would show what the persistent classes pick up.
- **Test 5** awaits Simon's recheck of the 12 stage-3 slides.
- **The colocalization-excess slide mean** (a viewer feature) is missing from the baselines, because it needs a cohort-wide fit.

Per the prompt: Phase 2 (TOGL) does not start. Nothing about the field, statistic or groups was changed after the results. The diagnostics in "Why it failed" are exploratory.
