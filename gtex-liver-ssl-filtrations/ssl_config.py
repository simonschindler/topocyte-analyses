"""Settings of the self-supervised filtration study, fixed before any training (2026-12-02; spec
docs/superpowers/specs/2026-12-02-ssl-filtrations-design.md). Never changed after seeing results.

Code of ../gtex-liver-topo-gnn (GFL model, persistence, rendering, evaluation) is imported read-only; nothing there is
written. Outputs of this study go to out/ (git-ignored).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOPO = HERE.parent / "gtex-liver-topo-gnn"
OUT = HERE / "out"
if str(TOPO) not in sys.path:
    sys.path.insert(0, str(TOPO))

# model
K = 16
HIDDEN = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 60
BATCH = 8           # slides per step (16 graphs: each real slide and its null)
DECORR = 0.1        # weight of the decorrelation penalty on per-tile filtration values
# nulls (scales in tiles; block side b, disk radius r)
BLOCK_SIZES = (3, 6, 12)
DISK_RADII = (1, 3, 6)
IAAFT_ITERS = (1, 10, 50)  # surrogate null (null 3, added 2026-12-02 after nulls 1 and 2 failed the gate)
IAAFT_PAD = 8       # tiles of zero padding around each piece's bounding box
MIN_PERMUTED = 0.5  # a slide is skipped for a null scale when fewer tiles than this share are moved
# gates
GATE_AUROC = 0.60   # a null passes when a non-topological baseline separates it from real at most this well
FIT_LO = 0.60       # fit check: lower 95% CI bound of held-out real-vs-null AUROC must exceed this
# survival of a filtration (R1-R3)
SURVIVE_STD = 0.05
SURVIVE_DAUROC = 0.01
# probe summaries
P0 = 0.1
P1 = 0.1
MIN_BASIN = 4                 # tiles
H1_AREA_MM2 = (0.2, 7.0)      # enclosed area of nodule-sized regions
PROBE_ALPHA = 10.0
KMEANS_K = 16
# seeds and resampling
SEEDS = (0, 1, 2)
FIT_SEED = 20261202
N_BOOT = 2000
FIT_DRAWS = 4
TILE_MM = {"fm": 0.112, "comp": 0.1}
