# Result: approach A closed at the null-validity gate (2026-12-02)

**Status:** closed by Simon on 2026-12-02. This is a negative result. No filtration was trained.

**Question:** can Graph Filtration Learning (GFL), trained without labels to tell real liver slides from a null that
keeps their composition but destroys their arrangement, learn filtrations whose topology describes how
microenvironments are arranged? (Spec, approach A:
[`../docs/superpowers/specs/2026-12-02-ssl-filtrations-design.md`](../docs/superpowers/specs/2026-12-02-ssl-filtrations-design.md).)

**Answer from this pass:** the question could not be asked as posed. Each of the 18 nulls tested was told apart from
real tissue by simple statistics that need no topology. The best null reached AUROC 0.95; the gate required ≤ 0.60.
GFL trained against any of these nulls would have learned what those statistics already detect, so the spec's stop
rule applied before training.

## The gate

The spec fixed a null-validity gate before any training. For each candidate null, a logistic regression (5-fold, grouped
by slide) separates real slides from null slides using non-topological statistics:
- mean feature distance between neighbouring tiles;
- Moran's I per channel;
- for the rearrangement nulls, the contrast of that distance across patch seams;
- per-channel means and variances.

A null passes at AUROC ≤ 0.60.

**Data:** 514 slides (502 benchmark + 12 dev), on two tile graphs with 4-neighbour edges:
- **Virchow2:** 112 µm tiles, 64 principal components of the Virchow2 embeddings;
- **composition:** a 100 µm grid, 14 cell-type shares plus log cell density.

Code: `gate.py`, `nulls.py`, `surrogate.py`. Outputs (not in git): `out/gate/gate.csv` and `out/gate/rows/`. Slurm jobs
13996593 (nulls 1 and 2) and 13997093 (null 3).

### Nulls 1 and 2: rearrangements that keep composition exactly

Whole blocks (b × b tiles) or disks (radius r) lying inside the tissue are permuted across the slide, each rotated by a
random multiple of 90°. Tiles outside whole patches stay where they are. A slide was skipped for a scale when fewer
than 50% of its tiles fell in whole patches.

| Null | Patch size (tiles across) | Virchow2 AUROC (slides) | Composition AUROC (slides) |
|---|---|---|---|
| block b = 3 | 3 | 1.000 (514) | 1.000 (514) |
| block b = 6 | 6 | 1.000 (512) | 1.000 (513) |
| block b = 12 | 12 | 1.000 (368) | 1.000 (490) |
| disk r = 1 | 3 | 1.000 (502) | 1.000 (512) |
| disk r = 3 | 7 | 0.991 (52) | 1.000 (220) |
| disk r = 6 | 13 | 0.920 (5) | 1.000 (54) |

Disks on a square lattice cover only about 50% of the tiles, so at r ≥ 3 most slides were skipped. Those two rows rest
on few slides.

**Why they fail** (`out/diag/gate_diag.csv`):
- **Seams.** The seam contrast alone gives AUROC 1.0 in all 12 configurations. Real tissue changes gradually from tile
  to tile, but every moved patch creates abrupt jumps at its edge. On Virchow2, the median seam contrast is about 7
  for nulls against about −0.4 for real slides.
- **Smoothness.** Without the seam statistic, Moran's I still separates real from null: AUROC 0.73 to 1.0; lowest at
  block 12 on Virchow2.

These seams are unavoidable: any rearrangement of whole tiles that keeps composition exact creates them.

### Null 3: seam-free surrogates (multichannel IAAFT)

Each tissue piece is phase-randomised with one random phase field shared by all channels. Iterations then alternate a
spectrum step, which rotates all channels by a common phase at each frequency, with an exact rank remapping of each
channel's values.

What the surrogate keeps:
- each channel's values exactly;
- approximately, each channel's spatial autocorrelation and the cross-correlations between channels.

What it gives up: the multiset of tile vectors. The scale of this null is the number of iterations.

| Iterations | Virchow2 AUROC | Composition AUROC |
|---|---|---|
| 1 | 0.989 | 0.998 |
| 10 | 0.984 | 1.000 |
| 50 | 0.950 | 0.992 |

All 514 slides are used at every scale.

**Why they fail** (`out/diag/iaaft_diag.py` on the gate rows; `out/diag/iaaft_tails.py` on 60 slides per graph at 50
iterations):
- **Per-channel autocorrelation is close on Virchow2.** Median Moran's I differs by at most 0.024 per PC, and Moran's I
  alone gives AUROC 0.69. On composition it is worse: Moran's I alone gives 0.89.
- **The surrogates are rougher overall.** Summed over channels, the mean squared neighbour difference is about 10%
  higher than real on Virchow2 (364 against 330) and about twice as high on composition (0.072 against 0.035).
  - Likely causes: the zero-filled tissue outlines, and the cell-type shares, which are mostly zeros and make rank
    remapping work against the target spectrum.
  - This is a limit of the method, not of the tissue.
- **Real tissue has more near-identical neighbours.** On Virchow2, the 10th percentile of neighbour distance is 7.6
  for real slides against 9.7 for surrogates, and the neighbour distances are slightly more heavy-tailed (kurtosis
  4.7 against 4.4).
  - This fits tissue built from homogeneous patches with sharp edges, which a phase-randomised field does not
    reproduce.
  - This part is genuine structure, close to what the study set out to describe. But a single summary statistic
    already detects it.

## What this means

- **Nulls that keep composition exactly** are trivially detectable at tile scale because of their seams. A model
  trained against them would learn to detect seams.
- **Seam-free surrogates** remove the seams but leave two differences: a residual mismatch in smoothness, and a real
  excess of homogeneous patches in tissue. Both are detectable without topology. Training GFL against them could not
  show that topology adds anything, which was the point of the design.
- **What this does not show.** It does not show that liver microenvironments lack organisation beyond second-order
  statistics. The neighbour-distance tails suggest they have it. It shows that "real versus null" is the wrong
  objective for isolating the topological part of that organisation in this data.

## What was built and stays usable

Commits 49182fa..1d0765f on branch `gtex-liver-topo-gnn`; 26 tests pass under Slurm.

- **`graphs.py`:** loads both tile graphs with 4-neighbour edges and the H1 dual edges. Also covers the 12 dev slides.
- **`nulls.py`:** block and disk rearrangement nulls (exact composition) and their seam masks.
- **`surrogate.py`:** multichannel IAAFT on irregular tissue pieces.
- **`gate.py`:** the null-validity gate. `gate.py run [null ...]` merges its results into `gate.csv`.
- **`ssl_model.py`:**
  - `SSLNet`: GFL with no GIN layer, or with one;
  - the decorrelation penalty.
  - Tested, never trained.

Tasks 5 to 10 of the plan (training, fit check, diagrams, probe, stability) were not run.

## Open directions (not pursued here)

- **Contrastive objective (approach B in the spec).** It needs no null, but nothing in it rewards arrangement in
  particular.
- **Use the gate statistics as a baseline instead of a gate.** Train GFL against null 3 anyway and ask whether
  topological features add discrimination beyond the logistic baseline. The headroom is small: the baseline AUROC is
  already 0.95.
- **Better surrogates for composition.** Model the shares on a log-ratio scale.
