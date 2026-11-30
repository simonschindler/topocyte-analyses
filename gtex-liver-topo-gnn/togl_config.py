"""Minimal TOGL benchmark settings, fixed before any training (2026-11-29). Simon: "Do a minimal TOGL benchmark
overnight ... Reasonable setup. You're the boss." Phase 1 and 1b were no-go; this runs as an exploratory benchmark,
not as the gated Phase 2 of the prompt.

Deviations from prompt 5.2, chosen to fit a minimal overnight run:
- Graph: coarse 100 µm grid graph (4-neighbour, planar), not the cell-level Delaunay graph. Node features: the 14
  smoothed cell-type shares and log cell density (togl_graphs.py). The prompt lists this graph as the cheap one.
- Fixed hyperparameters, no nested tuning; fixed epochs, no early stopping (the held-out fold never selects anything).
- 3 repeats of 5-fold CV, each repeat with its own split and seed (the prompt asks for >= 3 seeds).
- Not done: control (c) (a filtration initialised to the stromal fraction), GCN/GAT, tile graphs, dimension 1,
  the stability analysis of learned maps, viewer export.

Primary comparison, fixed now: on the ordinal fibrosis stage (0, 1, 2, 4; 502 slides), the out-of-fold Spearman
correlation of TOGL vs GIN and of TOGL vs the capacity control, as paired differences with bootstrap CIs over slides,
averaged over repeats. Secondary: AUROC of the same predictions for the 38 nodular slides against their 76 matched
controls. Baseline: ridge regression on the 14 slide-level type shares plus the Phase 1 primary statistic, same splits.
"""
import os
from pathlib import Path

# Variant "comp": 100 µm grid, cell-type composition features (togl_graphs.py). Variant "fm" (added 2026-11-29 on
# Simon's request): 112 µm tile graph, Virchow2 embeddings reduced to 64 PCs (togl_fm_graphs.py); everything else,
# including the splits (out/togl/splits.csv), models and hyperparameters, unchanged. Trained on one L4 GPU.
VARIANT = os.environ.get("TOGL_VARIANT", "comp")
# TOGL_SYM=1 (2026-11-30, Simon): the stored edge lists hold each grid edge once (right/down), so GIN message passing
# only saw left/upper neighbours; with SYM the edges are symmetrised at load time (both directions) and all outputs go
# to out/<name>_sym. Persistence is unaffected (union-find ignores direction). Graph files are shared.
SYM = os.environ.get("TOGL_SYM", "0") == "1"
_NAME = {"comp": "togl", "fm": "togl_fm"}[VARIANT]
GRAPHS = Path(__file__).resolve().parent / "out" / _NAME / "graphs"
OUT = Path(__file__).resolve().parent / "out" / (_NAME + ("_sym" if SYM else ""))
OUT_COMP = Path(__file__).resolve().parent / "out" / ("togl" + ("_sym" if SYM else ""))
SPLITS = Path(__file__).resolve().parent / "out" / "togl" / "splits.csv"
MODELS = ("gin", "togl", "control")
# Domain regularisation (togl_model.py; 2026-11-29), two strengths fixed before training, no tuning on held-out folds:
# (lambda_tv, lambda_topo). Runs as extra models with the same splits, seeds and settings (togl_train.py run_reg).
REGS = {"weak": (0.1, 0.1), "strong": (1.0, 1.0)}
REG_MODELS = ("togl_regweak", "togl_regstrong", "control_regstrong")
# Version 2 (togl_model.py, regularise=2; fixed 2026-11-29 before training): IQR-normalised log TV and area-weighted
# top-bar share, min_area = 1 mm^2 in nodes (100 µm bins: 100; 112 µm tiles: 80), lambdas (1.0, 1.0).
REGS["v2"] = (1.0, 1.0)
REG_VERSION = {"weak": 1, "strong": 1, "v2": 2}
MIN_AREA = {"comp": 100.0, "fm": 80.0}[VARIANT]
REG2_MODELS = ("togl_regv2", "control_regv2")
# Slide-level readout from vectorised persistence diagrams (gfl_model.py; 2026-11-30, Simon): "gfl" and its control
# "gfl_values" (degenerate bars (f, f): value distributions without connectivity). Run with TOGL_SYM=1; the GIN and
# ridge baselines of the same output folder are the comparisons. Same splits, seeds, epochs and optimiser.
GFL_MODELS = ("gfl", "gfl_values")
# With dimension-1 bars (enclosed regions; loops around tissue gaps ignored): H0 + H1, and H1 alone (Simon, 2026-11-30).
GFL_H1_MODELS = ("gfl_h01", "gfl_h1")
REPEATS = 3
FOLDS = 5
SEED = 20261129
HIDDEN = 64
K = 8
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 60
BATCH = 8
N_BOOT = 2000
