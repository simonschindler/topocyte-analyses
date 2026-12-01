# MAE summary page — design (short)

Approved by Simon 2026-12-01.

## Intent
One new self-contained HTML page that summarises the stage-prediction error (MAE) of every model trained in the
study, as a third document beside `report_phase1.html` and `report_phase2.html`. It feeds the same decision: is
persistent homology a valid direction for detecting fibrosis/cirrhosis in WSIs.

## Scope
- **Metric:** MAE only (Simon: "Then just report MAE"). No F1/accuracy: the models are stage regressors, and with
  418 of 502 slides at stage 0 class metrics would need arbitrary cut-offs.
- **Phase 2 only.** Phase 1 fitted no stage predictor (single-statistic tests and two nodular-vs-control logistic
  models), so it has no MAE; the page says so in one line.
- **Non-goals:** new training, new eval metrics in `togl_eval.py`, changes to the two existing reports.

## Data (all from files)
- Out-of-fold predictions `out/<run>/preds/<model>_r<R>_f<F>.csv` (`slide,y,pred`), runs `togl_sym` (composition,
  symmetrised), `togl_fm_sym` (Virchow2, symmetrised), `togl`, `togl_fm` (one-way, superseded by 4.5). 12 models in
  the sym runs, 8 in the one-way runs; 3 repeats × 5 folds; 502 slides.
- Ridge baselines are not saved as files: recompute them with `togl_eval.ridge_oof` (composition, both graphs) and
  `togl_eval.ridge_fm_oof` (Virchow2 only), same splits, as the eval does.
- True stage from the preds' `y` (stages 0, 1, 2, 4).

## Computation
- MAE = mean over slides of |pred − stage|, raw prediction (not clipped), then mean over the 3 repeats.
- 95% CI: bootstrap over slides (resample slides, recompute the repeat-mean MAE), as the reports' Spearman CIs.
- Reference: "always predict stage 0", MAE = mean stage (0.43 on these 502 slides) — computed, not typed.
- Matched pairs for ΔMAE (paired bootstrap over slides): togl−control, togl_regstrong−control_regstrong,
  togl_regv2−control_regv2, gfl−gfl_values, gfl_h01−gfl_values, gfl_h1−gfl_values. togl_regweak has no control:
  listed as "no matched control".

## Page
1. Overall MAE per model, dot + CI, one panel per graph (composition, Virchow2). Symmetrised runs in full colour,
   one-way runs grey and labelled "superseded by 4.5". Ridge baselines and the always-0 line drawn across.
2. MAE by true stage (0, 1, 2, 4) per model (sym runs), to show whether fibrotic slides are predicted well.
3. Paired ΔMAE of each topological model against its matched control, with CI (negative = topology helps).
4. Table of every value, the commit stamp and the rebuild command.

## How (Claude's calls)
- Reuse `report/parts.py` (figures, tables, stamp, size check) and the build pattern of `report/build_report.py`;
  new module `report/mae_summary.py` (compute) + a `mae` phase in the builder or its own entry point, sbatch build.
- Output `report_mae.html` at the study root, committed like the other reports (≤ 25 MB; expected < 2 MB).
- Numbers rendered from the computed tables, never typed; tests on the MAE/bootstrap functions with a tiny fixture.
