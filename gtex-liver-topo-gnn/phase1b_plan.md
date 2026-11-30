# Phase 1b plan: a collagen-sensitive field from vision-language tile scores (draft, for approval)

Phase 1 failed (`phase1_report.md`). The likely causes were that the cell-derived field measured how much stroma there
is rather than how it is arranged, and that HistoPLUS cannot see collagen. Phase 1b keeps everything from Phase 1
except the field.

## The field
- Source: the histopath pipeline's precomputed similarity of every 226 px (112 µm) tile to 150 text prompts, for CONCH,
  PLIP and OmiCLIP (`<model>_tiles_text_similarity.h5ad`). Coverage: 517 of 518 needed slides for CONCH, 518 of 518 for
  PLIP and OmiCLIP.
- Grid: each tissue piece is its own 226 px lattice; the mask is where tiles exist. Persistence is computed per piece
  and summed per mm² of tissue.
- Candidates (dev set, viewer on port 8766), for each model:
  - the prompt `Hepatic fibrosis`;
  - the mean of six scar prompts (`Hepatic fibrosis`, `Portal tract fibrosis`, `Fibrosis`, `Dense connective tissue`,
    `Extracellular matrix`, `Stromal fibrosis`);
  - that mean minus the mean of `Epithelium` and `Simple cuboidal epithelium`.
- Proposed, against Phase 1's main failure: **rank-normalise the field within each slide** (tile scores to [0, 1]
  quantiles). Then the statistic cannot measure the amount of scar, only its arrangement; the amount stays in the
  composition covariates of test 2.

## To fix on the dev set, before any test
1. The candidate (Simon picks it in the viewer).
2. Raw or rank-normalised (proposed: rank-normalised).
3. Masked Gaussian smoothing of 0 or 1 tile.
4. The secondary threshold τ, in the units of the chosen field.

## Unchanged from Phase 1
- The same groups, controls, ordinal series and dev set.
- Tests 1–8 and the go/no-go readings in `phase1_config.py`.
- IAAFT for test 4.
- The same baselines, plus Phase 1's own primary statistic as a baseline.

## Caveats
- This is a second attempt on the same cohort. It is reported as such, and its p-values are not corrected after the
  fact.
- At 112 µm, a tile is wider than a thin septum, so a scar score describes the tile's content.
- The prompt set is generic. Liver-specific prompts would need the text encoders: PLIP's is public, CONCH's is gated
  on Hugging Face and needs a token.
