"""Phase 1b settings (collagen-sensitive field from precomputed VLM tile scores), fixed before any test.

Simon (2026-11-27, on the road): the agent picks the candidate; run both raw and rank-normalised fields; use only the
precomputed tile-text similarities. Everything not set here is as in phase1_config.py (groups, controls, dev set,
tests, go/no-go readings, IAAFT for test 4).

Candidate, picked by the agent from the dev-set sanity table (out/vlm_fields/sanity.csv) before any persistence was
computed: OmiCLIP, mean similarity to six scar prompts (vlm_fields.CANDIDATES["omiclip_scar_ensemble"]). Reasons: prompt
ensembles over single prompts (CONCH's 'Hepatic fibrosis' ran opposite to the stroma); of the ensembles, it was higher
on nodular than control dev slides and tracked the per-tile stromal + immune share most closely (median rho 0.62 on
nodular slides, PLIP 0.49, CONCH 0.31). The 'minus epithelium' contrasts had negative or mixed correlations.

Two analyses, both reported, each with its own go/no-go: "raw" (tile scores as they are) and "rank" (each slide's tile
scores replaced by their quantiles in [0, 1] before smoothing, so the field carries arrangement, not amount). A pass
in only one of the two is reported as such; neither is preferred after the fact.
"""
CANDIDATE = "omiclip_scar_ensemble"
NORMALISATIONS = ("raw", "rank")
SIGMA_TILES_OPTIONS = (0.0, 1.0)  # chosen per normalisation on the dev set: the larger dev AUROC (6 v 6) of the
# primary statistic; ties go to 1.0
SENSITIVITY_SIGMA_TILES = (0.0, 1.0, 2.0)  # test 7 (the tile size cannot change)
TAU_RANK = 0.1  # secondary statistic threshold for rank fields
TAU_RAW_FRACTION = 0.1  # raw fields: tau = this x (98th - 2nd percentile of the field pooled over the 6 dev controls)
BOUNDARY_TILES = 2  # 2 tiles = 224 µm, the reading of Phase 1's 200 µm boundary rule on the tile grid
ISLAND_QUANTILE = 75  # fixed-threshold islands: below the 75th percentile of the field pooled over the dev controls
TEST2_COVARIATES = ("vlm_mean_raw", "share_stromal_immune", "cell_density_per_mm2", "vlm_morans_i")
N_NULL = 100  # per slide: tile-score shuffles within each piece (the label-shuffle analogue) and IAAFT surrogates
