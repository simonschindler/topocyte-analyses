# Minimal TOGL benchmark: no gain from learned filtrations

Date: 2026-11-29. Settings fixed before training in `togl_config.py`. Code: `togl_persistence.py` (dimension-0
persistence in Numba, tested against GUDHI), `togl_model.py`, `togl_graphs.py`, `togl_train.py`, `togl_eval.py`.
Numbers: `out/togl/results.json`. W&B group `togl-minimal`: 45 runs, metrics only.

## Setup (exploratory; Phase 1 and 1b were no-go)
- **Graph:** one node per 100 µm bin of tissue, 4-neighbour edges (planar); median 10.8k nodes per slide. Node features:
  14 smoothed cell-type shares and log density.
- **Task:** ordinal fibrosis stage (0: 418, 1: 26, 2: 20, 4: 38 slides; dev set excluded), weighted MSE so each stage
  weighs the same.
- **Models:**
  - GIN (3 layers, 64 units, mean + max pooling);
  - GIN + TOGL (one layer after the first GIN layer, k = 8 learned filtrations, dimension 0);
  - capacity control: the same layer with persistence set to zero.
- **Protocol:** 3 repeats × 5 stratified folds, identical splits for every model, fixed hyperparameters, 60 epochs.
- **Baseline:** ridge regression on the slide composition plus the Phase 1 statistic.
- **Compute:** CPU only, because this project may not use the gpu partition: 10.2 CPU-node-hours, 0 GPU-hours. One TOGL
  run took at most 16 minutes.

## Results (out-of-fold, mean over 3 repeats)

| Model | Spearman with stage | AUROC stage 4 vs 0 | AUROC nodular vs matched controls |
|---|---|---|---|
| GIN | 0.488 | 0.980 | 0.972 |
| GIN + TOGL | 0.495 | 0.985 | 0.979 |
| Capacity control | 0.505 | 0.987 | 0.980 |
| Ridge: composition + Phase 1 statistic | 0.499 | 0.989 | 0.986 |

Paired differences in Spearman, 95% bootstrap CI over slides:

| Comparison | Δ Spearman | 95% CI |
|---|---|---|
| TOGL − GIN | +0.007 | −0.015 to 0.030 |
| **TOGL − capacity control (the primary comparison)** | **−0.010** | **−0.024 to 0.003** |
| Control − GIN | +0.017 | −0.004 to 0.040 |
| TOGL − ridge | −0.004 | −0.050 to 0.040 |

## Reading
- **TOGL adds nothing.** It is no better than the same layer without persistence; the point estimate is slightly
  worse.
- **Graph learning itself adds nothing either.** All three GNNs match a linear model on slide composition.
- **The ceiling is low.** Stage 4 against stage 0 is near-perfect for every model (AUROC 0.98–0.99). Spearman around
  0.5 reflects stages 1 and 2, which the models barely tell apart from stage 0.
- **This agrees with Phase 1 and 1b.** On this cohort and these labels, composition carries the fibrosis signal, and
  neither fixed nor learned topology adds to it.

## Not done
- The cell-level Delaunay graph, nested tuning, GCN and GAT, tile graphs with foundation-model embeddings.
- Control (c), the stability analysis of the learned maps, and the viewer export.
- A larger version would most likely only change these results if it used a target where composition is not already
  enough.
