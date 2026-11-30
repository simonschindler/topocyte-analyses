"""Phase 1 settings, fixed on the development set before any test (Simon, 2026-11-27). Do not change after tests.

Field choice: Simon picked the stromal + immune fraction among the candidates shown in the viewer (dev set only).
Bandwidth: sigma sweep 50/75/100/150 µm on the dev set (out/sigma_sweep/); 100 µm chosen; 150 µm blurred distinct
rings, 50-75 µm were dominated by small noise classes. The primary statistic is the prompt's, unchanged.
"""
PRIMARY_FIELD = "stromal_immune_frac"
SECONDARY_FIELDS = ("si_coloc_excess", "both_enriched")
NEGATIVE_CONTROL_FIELD = "density"
BIN_UM = 50.0
SIGMA_UM = 100.0
SENSITIVITY_SIGMA_UM = (50.0, 150.0)  # test 7: ±50%
SENSITIVITY_BIN_UM = (25.0, 75.0)  # test 7: ±50%
K = 15  # nearest neighbours of the colocalization excess (secondary field)
PRIMARY_STATISTIC = "total finite H1 persistence of the superlevel sets per mm² of tissue"
SECONDARY_TAU = 0.1  # count of H1 classes with persistence >= TAU per mm²
CONTROLS_PER_CASE = 2
SEED = 20261127
TEST4_NULL = "iaaft"  # Simon, 2026-11-27: IAAFT for the go/no-go; plain phase-randomised reported alongside

# Go/no-go readings of prompt 4.7, fixed before any group-level result (2026-11-27). The prompt's words are vague;
# these are the agent's readings and are reported as such.
N_BOOT = 2000  # bootstrap resamples of matched sets (one case and its controls) for confidence intervals
CV_REPEATS = 20  # repeated 5-fold CV by matched set (fPCA baseline: 5 repeats, its fits are slow)
T1_CI_LEVEL = 0.95  # test 1: the AUROC CI must exclude 0.5 and the point >= the best single baseline (orientation-free)
T2_ALPHA = 0.01  # test 2: likelihood-ratio test of adding the primary statistic; CV AUROC must also rise
NULL_PERCENTILE = 95  # tests 3-4: a slide "exceeds" its null if observed > this percentile of its 100 null values
CLEAR_MAJORITY = 2 / 3  # tests 3-4: share of nodular slides that must exceed their null
CONTROL_RATE_MAX = 0.5  # tests 3-4: "far less often in controls": control rate <= this x the nodular rate
T6_ALPHA = 0.05  # test 6: Jonckheere-Terpstra (raw) and Spearman of the adjusted statistic, both one-sided, < this,
# and the stage medians of the primary statistic non-decreasing over the stages present ("monotone")
