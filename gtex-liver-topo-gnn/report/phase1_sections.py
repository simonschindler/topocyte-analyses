"""The sections of the Phase 1 report (Phase 0, Phase 1, Phase 1b), spec 6.2. Each render function takes the build
context and returns the section body.

Every number from an output, a config or a group table is rendered through sources.Numbers (N(src) / N.chip(src) /
N.svg_text(src)), which reads it from its file and tags it with data-src and data-value; the test
report/test_phase1_report.py checks each tag against the file. Numbers found in no file are not written: the text says
"not recorded" or leaves the claim out. The prose is rewritten from phase0_report.md, phase1_report.md,
phase1b_report.md and phase1b_plan.md; the pre-fixed criteria are quoted from the prompt (4.7) at build time.
"""
from __future__ import annotations

import ast
import base64
import html
import importlib.metadata
import json
import re
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from report import parts
from report.sources import Numbers

R1 = "out/phase1/results.json#"
R1B = "out/phase1b/results.json#"
DEV1B = "out/phase1b/dev_choice.json#"
MORPH = "out/phase1/morphometry_threshold.json#"
C1 = "phase1_config.py#"
C1B = "phase1b_config.py#"
GROUPS = "phase1_groups.csv#"
ORD = "phase1_ordinal.csv#"
REVIEWED = "review/liver_cohort_review_reviewed.csv#"
COHORT = "liver_cohort_review.csv#"
CELLS = "recon/out/cells_per_slide.csv#"
DEV = "dev_set.csv#"
PANEL = "report/panel_phase1.csv#"
CHECK = "out/phase1/display_check.csv#"
VIEWER_SLIDES = "out/phase1/viewer_slides.csv#"

P1_PORT = 8767
# No fixed tunnel command: share-port prints the one for the current session (socket path and host may change).
TUNNEL = f"run share-port {P1_PORT} on the login node, then the command it prints on your laptop"
MAP_WIDTH = 240
HE_WIDTH = 480
GROUP_LABEL = {"nodular": "nodular cirrhosis", "non_nodular_fibrosis": "non-nodular fibrosis", "control": "control"}

BASELINE_LABEL = {
    "share_stromal_immune": "global stromal + immune share",
    "share_stromal": "global stromal share",
    "share_immune": "global immune share",
    "cell_density_per_mm2": "total cell density",
    "morans_i": "Moran's I of the field",
    "n_islands_per_mm2": "fixed-threshold islands per mm²",
    "nb_entropy": "neighbourhood entropy (slide mean)",
    "nb_kl": "neighbourhood KL divergence (slide mean)",
    "nb_homotypic_excess": "neighbourhood homotypic excess (slide mean)",
    "composition_vector_cv": "cell-type composition vector (CV)",
    "fpca_all_cv": "Betti-curve fPCA, all four (CV)",
    "fpca_h0_none_cv": "Betti-curve fPCA, H0 (CV)",
    "fpca_h1_none_cv": "Betti-curve fPCA, H1 (CV)",
    "fpca_h0_cosine_cv": "Betti-curve fPCA, H0 cosine (CV)",
    "fpca_h1_cosine_cv": "Betti-curve fPCA, H1 cosine (CV)",
    "phase1_primary": "Phase 1 primary statistic",
    "vlm_mean_raw": "VLM scar score, slide mean",
    "vlm_morans_i": "Moran's I of the VLM field",
    "raw_islands": "fixed-threshold islands (raw field)",
    "rank_islands": "fixed-threshold islands (rank field)",
}


# --- small helpers ------------------------------------------------------------------------------------------------

def _N(ctx) -> Numbers:
    if "N" not in ctx:
        ctx["N"] = Numbers(ctx["root"])
    return ctx["N"]


def _ul(items) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def _tbl(head, rows, caption="") -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    cap = f"<caption>{caption}</caption>" if caption else ""
    return f'<div class="table-box"><table>{cap}<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _ci(N, base, fmt="{:.2f}") -> str:
    return f"{N(base + 'auroc', fmt)} (95% CI {N(base + 'ci.0', fmt)}–{N(base + 'ci.1', fmt)})"


def _md_inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", s)


def _md_block(text: str) -> str:
    """The few markdown forms of the prompt: paragraphs and '- ' bullet lists, **bold**, `code`."""
    out, bullets, para = [], [], []

    def flush():
        if para:
            out.append(f"<p>{_md_inline(' '.join(para))}</p>")
            para.clear()
        if bullets:
            out.append(_ul(_md_inline(b) for b in bullets))
            bullets.clear()

    for line in text.splitlines():
        s = line.strip()
        if not s:
            flush()
        elif s.startswith("- "):
            if para:
                flush()
            bullets.append(s[2:])
        else:
            if bullets:
                flush()
            para.append(s)
    flush()
    return "\n".join(out)


def prompt_section(root: Path, start: str, end: str) -> str:
    text = (Path(root) / "togl_liver_benchmark_agent_prompt.md").read_text()
    i = text.index(start)
    j = text.index(end, i)
    return "\n".join(text[i:j].splitlines()[1:])


def config_values(path: Path) -> dict:
    """Module-level constants of a config file, evaluated as written (no import)."""
    vals = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                vals[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(path), "eval"),
                                                {"__builtins__": {}})
            except Exception:  # noqa: BLE001 - a non-literal constant is shown as its source text
                vals[node.targets[0].id] = ast.unparse(node.value)
    return vals


def _wandb_group(path: Path):
    m = re.search(r'group="([^"]+)"', path.read_text()) if path.exists() else None
    return m.group(1) if m else None


def _sha(root, rel) -> str:
    h = parts.file_sha256(Path(root) / rel)
    return f"{rel}: {h or parts.NOT_RECORDED}"


GATES = [("1", "test1.pass"), ("2", "test2.pass"), ("3", "test3_shuffle.pass"), ("4", "test4_iaaft.pass"),
         ("6", "test6.pass")]


def _join(xs):
    xs = list(xs)
    return ", ".join(xs[:-1]) + (" and " if len(xs) > 1 else "") + xs[-1] if xs else ""


def _gate_summary(N) -> str:
    """Which of the five go/no-go tests failed and passed, from their pass flags in results.json."""
    failed = [t for t, k in GATES if N.value(R1 + k) is False]
    passed = [t for t, k in GATES if N.value(R1 + k) is True]
    out = []
    if failed:
        out.append(f"Test{'s' if len(failed) > 1 else ''} {_join(failed)} failed")
    if passed:
        out.append(f"test{'s' if len(passed) > 1 else ''} {_join(passed)} passed")
    return "; ".join(out) + "; all five must pass."


# --- 0. verdict ---------------------------------------------------------------------------------------------------

def verdict(ctx) -> str:
    N = _N(ctx)
    return f"""
<div class="verdict"><strong>Phase 1: {N.chip(R1 + 'go', 'GO', 'NO-GO')}</strong>
<strong>Phase 1b raw: {N.chip(R1B + 'raw.go', 'GO', 'NO-GO')}</strong>
<strong>Phase 1b rank: {N.chip(R1B + 'rank.go', 'GO', 'NO-GO')}</strong></div>
<p><strong>Question.</strong> Does fixed persistent homology see the ring structure of nodular cirrhosis in H&amp;E
whole-slide images, beyond what the amount of scar-associated cells already tells? Phase 1 is the positive control
the benchmark prompt puts before any learned filtration: cubical persistence of a scar-proxy field built from
HistoPLUS cell types, tested against matched controls with criteria fixed in advance (prompt 4.7).</p>
<p><strong>Phase 1 failed.</strong> The primary statistic (total H1 persistence of the superlevel sets per mm²)
separates nodular cirrhosis from matched controls with AUROC {_ci(N, R1 + 'test1.primary.')}, but the best single
baseline, the cell-type composition vector, reaches {N(R1 + 'test1.best_baseline.auroc', '{:.2f}')}. Added to a
composition-and-clustering model it changes the cross-validated AUROC by {N(R1 + 'test2.delta', '{:.3f}')}
(likelihood-ratio p = {N(R1 + 'test2.p', '{:.2f}')}). Nodular slides exceed their label-shuffle null
({N(R1 + 'test3_shuffle.nodular.rate', '{:.0%}')} of nodular, {N(R1 + 'test3_shuffle.control.rate', '{:.0%}')}
of control slides) but not their IAAFT surrogates ({N(R1 + 'test4_iaaft.nodular.rate', '{:.0%}')} of nodular
slides). The stage trend disappears after adjusting for the global stromal + immune share and Hardy scale
(ρ = {N(R1 + 'test6.spearman_adjusted', '{:.2f}')}). {_gate_summary(N)}</p>
<p><strong>Phase 1b failed in both versions.</strong> A collagen-sensitive field from precomputed vision-language tile
scores (OmiCLIP, six scar prompts) gives AUROC {_ci(N, R1B + 'raw.test1.primary.')} raw and
{_ci(N, R1B + 'rank.test1.primary.')} rank-normalised, the latter lower in nodular slides than in controls.</p>
<p><strong>What it means for the PH question.</strong> On this cohort, with these two fields, the ring persistence of
a fixed filtration measures how much stroma, infiltrate or scar signal a slide has, not an arrangement beyond what
the field's spatial autocorrelation and value distribution produce. Composition and neighbourhood features already
separate the groups almost completely, so a topological statistic has a very high bar here. This does not test
persistent homology on a collagen-specific stain (trichrome, Sirius red), at other scales, or with a learned
filtration. The prompt says to stop after a failed Phase 1; the learned filtrations of Phase 2 were run later at
Simon's request as an exploratory benchmark and are reported separately (report_phase2.html).</p>
"""


# --- 1. question and criteria -------------------------------------------------------------------------------------

def question(ctx) -> str:
    N = _N(ctx)
    quote = _md_block(prompt_section(ctx["root"], "### 4.7", "## 5."))
    readings = [
        ("Test 1", f"the {N(C1 + 'T1_CI_LEVEL', '{:.0%}')} bootstrap CI (resampling matched sets, "
                   f"{N(C1 + 'N_BOOT', '{:d}')} resamples) excludes 0.5, and the point estimate is ≥ the best single "
                   "baseline, each baseline taken in its better orientation"),
        ("Test 2", f"the cross-validated AUROC rises (repeated 5-fold CV by matched set, {N(C1 + 'CV_REPEATS', '{:d}')} "
                   f"repeats) and the likelihood-ratio p &lt; {N(C1 + 'T2_ALPHA', '{:g}')}"),
        ("Tests 3–4", f"a slide exceeds its null if the observed value is above the {N(C1 + 'NULL_PERCENTILE', '{:d}')}th "
                      f"percentile of its null values; a clear majority is a nodular rate ≥ "
                      f"{N(C1 + 'CLEAR_MAJORITY', '{:.0%}')}; far less often in controls is a control rate ≤ "
                      f"{N(C1 + 'CONTROL_RATE_MAX', '{:.0%}')} of the nodular rate. Test 4 uses the "
                      f"<code>{parts.esc(N.value(C1 + 'TEST4_NULL'))}</code> null"),
        ("Test 6", f"Jonckheere-Terpstra on the raw statistic and Spearman on the adjusted statistic, both one-sided "
                   f"p &lt; {N(C1 + 'T6_ALPHA', '{:g}')}, and the stage medians non-decreasing over the stages present"),
    ]
    return f"""
<p>The question, from the prompt (section 4): if a fixed, interpretable filtration of a scar-proxy field cannot tell
nodular cirrhosis from matched controls beyond composition, learned filtrations (Phase 2) have no positive control
to build on. Phase 1 passes only if every criterion below holds on the primary statistic.</p>
<p><strong>The go/no-go criteria, quoted verbatim from the prompt, section 4.7 (fixed before any data were
analysed):</strong></p>
<blockquote class="prompt-quote">{quote}</blockquote>
<p><strong>Readings of the vague words, fixed in <code>phase1_config.py</code> before any group-level result
(2026-11-27).</strong> The prompt does not define "clear majority", "far less often" or "monotone"; these readings
are the agent's and are reported as such.</p>
{_tbl(["Criterion", "Reading fixed before the tests"], readings)}
<p>Two settings differ from the prompt's literal text, both decided by Simon before any test: the field is the
stromal <em>+ immune</em> fraction rather than the stromal fraction, chosen in the viewer on the development set
(section 2); and, as a method decision taken before any group result, test 4 uses IAAFT surrogates (same power
spectrum and same value distribution) rather than plain phase randomisation, which is reported alongside. Phase 1b reused these criteria unchanged (<code>phase1b_config.py</code>).</p>
"""


# --- 2. cohort, labels, proxy, dev set, groups --------------------------------------------------------------------

def cohort(ctx) -> str:
    N = _N(ctx)
    n_stage = lambda s: N(R1 + f"test6.n_per_stage.{s}", "{:d}")  # noqa: E731
    review_rows = [
        ["stage 4, nodular, included", N(REVIEWED + "count(fibrosis_stage_reviewed=4,architecture_reviewed=nodular,"
                                         "include_primary=yes)", "{:d}"),
         "nodular group and development set"],
        ["stage 3, nodular", N(REVIEWED + "count(fibrosis_stage_reviewed=3,architecture_reviewed=nodular)", "{:d}"),
         "Simon: show no nodules; recheck pending, so not in any group or in the stage-3 step of the series"],
        ["stage 3–4, non-nodular fibrosis", N(GROUPS + "count(group=non_nodular_fibrosis)", "{:d}"),
         "contrast group (test 5)"],
        ["not reviewable (no HistoPLUS cells, so not opened in the viewer)", parts.missing_html(),
         "named in phase0_report.md; no table column marks them"],
    ]
    match_rows = [[lvl, N(GROUPS + f"count(group=control,match_level={lvl})", "{:d}")]
                  for lvl in ("exact", "adjacent age", "other sex")]
    return f"""
<h3>Cohort and data</h3>
<p>The cohort table holds {N(COHORT + 'count()', '{:d}')} GTEx liver slides; {N(CELLS + 'count()', '{:d}')} of them
have HistoPLUS cells in the cluster object ({N(CELLS + 'sum(n_cells)', '{:,d}')} cells in total). Every slide with
cells has its H&amp;E file. Exclusions from the primary analyses follow prompt 4.1: <code>include_primary = no</code>,
review-queue slides left empty, <code>autolysis_in_note</code>, <code>quality_flag = preservation</code> and
<code>Hidden</code>. Slide IDs appear in this report; exact donor ages never do.</p>
<h3>Label review (Phase 0)</h3>
<p>Simon reviewed the {N(REVIEWED + 'count(review_order=*)', '{:d}')}-slide review queue in the viewer (H&amp;E plus
HistoPLUS cells, no new features shown), entering stage, architecture, whether a complete nodule lies in a piece, and
inclusion. The reviewed table is <code>review/liver_cohort_review_reviewed.csv</code>. Outcome for the Phase 1
groups:</p>
{_tbl(["Reviewed as", "Slides", "Use"], review_rows)}
<h3>Scar proxy and its justification</h3>
<p>HistoPLUS has no scar or collagen class, so the scar is seen through the cells in it. Phase 0 found fibroblast,
muscle-cell and lymphocyte shares higher in draft stage-4 slides than in clean controls
(<code>phase0_report.md</code> 2.2; per-slide counts in <code>recon/out/cells_per_slide.csv</code>) and proposed a
stromal proxy (fibroblasts, muscle and endothelial cells). Simon then asked for candidates that include immune cells,
because scar bands are heavily infiltrated, and chose among them in the viewer on the development set only:
<strong>stromal + immune fraction</strong> (<code>{parts.esc(N.value(C1 + 'PRIMARY_FIELD'))}</code>: fibroblasts,
muscle, endothelial and minor stromal cells plus lymphocytes, neutrophils, macrophages, plasmocytes and eosinophils,
divided by all cells). Secondary fields: <code>{parts.esc(', '.join(N.value(C1 + 'SECONDARY_FIELDS')))}</code>;
negative-control field: <code>{parts.esc(N.value(C1 + 'NEGATIVE_CONTROL_FIELD'))}</code>. Known weaknesses of the
proxy: fibroblast calls are common in normal liver too (stellate and sinusoidal nuclei), and dense scar has few
nuclei.</p>
<h3>Development set and the parameters chosen on it</h3>
<p>{N(DEV + 'count(group=nodular)', '{:d}')} nodular and {N(DEV + 'count(group=control)', '{:d}')} control slides
(<code>dev_set.csv</code>, seed {N(C1 + 'SEED', '{:d}')}, controls matched exactly) were set aside to choose the
parameters and take no part in any test. Chosen on them: the field (Simon, in the viewer); a bandwidth of σ =
{N(C1 + 'SIGMA_UM', '{:g}')} µm on {N(C1 + 'BIN_UM', '{:g}')} µm bins, from a sweep over 50, 75, 100 and 150 µm
(<code>out/sigma_sweep/</code>: 150 µm blurred distinct rings, 50–75 µm were dominated by small noise classes); the
secondary threshold τ = {N(C1 + 'SECONDARY_TAU', '{:g}')}; and the fixed-threshold morphometry threshold
{N(MORPH + 'threshold', '{:.3f}')} ({parts.esc(N.value(MORPH + 'rule'))}).</p>
<h3>Groups and matching</h3>
{_ul([
    f"Nodular cirrhosis: {N(R1 + 'n.nodular', '{:d}')} slides (reviewed stage 4, nodular, included, development "
    f"set removed); {N(GROUPS + 'count(group=nodular,complete_nodule_in_piece=yes)', '{:d}')} of them hold a complete "
    "nodule in a piece.",
    f"Controls: {N(R1 + 'n.control', '{:d}')} clean controls, {N(C1 + 'CONTROLS_PER_CASE', '{:d}')} per case, from "
    f"the {N(COHORT + 'count(clean_control_candidate=True,control_pool_excluded=False)', '{:d}')} eligible, matched "
    "greedily on Hardy scale (always exact), sex and age bracket. Simon looked at the selected controls before any test.",
    f"Non-nodular fibrosis contrast group: {N(R1 + 'n.non_nodular_fibrosis', '{:d}')} slides (the prompt's contact "
    "sheet asks for 5; only these exist).",
    f"Ordinal series (test 6): stage 0 {n_stage('0.0')} (clean pool), stage 1 {n_stage('1.0')}, stage 2 "
    f"{n_stage('2.0')}, stage 4 {n_stage('4.0')} (nodular only). Stage 3 contributes "
    f"{N(ORD + 'count(stage=3.0,include=True)', '{:d}')} slides: its nodular slides await the recheck.",
])}
{_tbl(["Control match level", "Controls"], match_rows, "How closely each control matches its case (Hardy scale is "
      "exact in every level).")}
"""


# --- 3. methods ---------------------------------------------------------------------------------------------------

def methods(ctx) -> str:
    N = _N(ctx)
    return f"""
<h3>Field</h3>
<p>Per tissue piece, cells are binned on a {N(C1 + 'BIN_UM', '{:g}')} µm grid; stromal + immune and total counts are
Gaussian-smoothed (σ = {N(C1 + 'SIGMA_UM', '{:g}')} µm) inside a tissue mask built from cell density, and the field is
their ratio, in [0, 1] and independent of overall cell density by construction. The negative-control field is the
total cell density.</p>
<h3>Cubical persistence</h3>
<p>GUDHI cubical persistence of the field: H1 of the superlevel sets (rings of high stromal + immune share around
parenchyma) and, as the prompt's consistency check, H0 of the sublevel sets (islands of parenchyma); in 2D the two are
dual. For every class the birth and death locations, the enclosed region and whether that region, grown by
{N('phase1_stats.py#BOUNDARY_BINS', '{:d}')} bins, meets the tissue-mask boundary are recorded.</p>
{_ul([
    f"<strong>Primary statistic</strong> (fixed in advance, as in the prompt): "
    f"{parts.esc(N.value(C1 + 'PRIMARY_STATISTIC'))}.",
    f"Secondary statistic: H1 classes with persistence ≥ {N(C1 + 'SECONDARY_TAU', '{:g}')} per mm².",
    "Each statistic is also computed without boundary-touching classes.",
    f"Duality check across all slides with stored classes: Spearman of superlevel H1 against sublevel H0 totals "
    f"{N(R1 + 'duality.spearman_h1_super_h0_sub', '{:.2f}')}, median ratio {N(R1 + 'duality.median_ratio', '{:.2f}')}. "
    "This is the value before the duality fix found in Phase 1b (section 6); the fix touched only the check, no "
    "statistic.",
])}
<h3>Statistics</h3>
<p>The unit of resampling and of cross-validation is the matched set (one case and its controls): bootstrap confidence
intervals over {N(C1 + 'N_BOOT', '{:d}')} resamples, and repeated 5-fold CV ({N(C1 + 'CV_REPEATS', '{:d}')} repeats;
the fPCA baseline 5, its fits are slow). Seed {N(C1 + 'SEED', '{:d}')}.</p>
<h3>Baselines the statistic has to beat (prompt 4.4)</h3>
<p>Per slide: global stromal, immune and stromal + immune shares; total cell density; the cell-type composition
vector (cross-validated logistic regression); Moran's I of the field; the fixed-threshold morphometry count (islands
of parenchyma below one threshold, no persistence); slide means of the viewer's neighbourhood features (entropy, KL
divergence, homotypic excess); and Betti-curve fPCA of alpha-filtration persistence at density slices, refitted
within the CV folds.</p>
<h3>Tests 1–8 (prompt 4.5)</h3>
{_ul([
    "1 Detection: AUROC of the primary statistic, nodular against matched controls, and of each baseline.",
    "2 Beyond composition: logistic regression on global stromal + immune share, total density and Moran's I, then "
    "the primary statistic added; change in CV AUROC and likelihood-ratio test.",
    "3 Label-shuffle null: cell-type labels permuted across positions within each slide, field and statistic "
    "recomputed (prompt: 100 times).",
    "4 Phase-randomised null: surrogates of each field with the same power spectrum; IAAFT (which also keeps the exact "
    "value distribution) for the go/no-go, plain phase randomisation alongside.",
    "5 Specificity: nodular against non-nodular fibrosis, adjusted for the global share; descriptive.",
    "6 Dose-response: trend over the ordinal stages, raw (Jonckheere-Terpstra, Spearman) and adjusted for the global "
    "share and Hardy scale (Spearman of the residuals).",
    f"7 Persistence against the fixed threshold, in tests 1 and 6, and under bin size "
    f"{N(C1 + 'SENSITIVITY_BIN_UM.0', '{:g}')} / {N(C1 + 'SENSITIVITY_BIN_UM.1', '{:g}')} µm and bandwidth "
    f"{N(C1 + 'SENSITIVITY_SIGMA_UM.0', '{:g}')} / {N(C1 + 'SENSITIVITY_SIGMA_UM.1', '{:g}')} µm (±50%).",
    "8 Negative control: tests 1 and 2 with H1 persistence of the total-density field.",
])}
"""


# --- 4. results ---------------------------------------------------------------------------------------------------

def _auroc_chart(N, rows, lo=0.5, hi=1.0) -> str:
    """Horizontal bars from lo; rows: (label, src, is_test). Values are svg texts tagged with their source."""
    w, lab, row_h, top = 720, 300, 22, 26
    x = lambda v: lab + (min(max(v, lo), hi) - lo) / (hi - lo) * (w - lab - 50)  # noqa: E731
    h = top + row_h * len(rows) + 10
    g = [f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{h - 8}"/>'
         f'<text class="tick" x="{x(t):.1f}" y="{top - 10}" text-anchor="middle">{t:.1f}</text>'
         for t in np.arange(lo, hi + 1e-9, 0.1)]
    for i, (label, src, is_test) in enumerate(rows):
        v = N.value(src)
        y = top + i * row_h
        cls = "bar-test" if is_test else "bar-base"
        if v is not None:
            g.append(f'<rect class="{cls}" x="{lab}" y="{y + 3}" width="{x(v) - lab:.1f}" height="{row_h - 8}"/>')
            g.append(N.svg_text(src, "{:.2f}", f"{x(v) + 4:.1f}", y + row_h - 8))
        g.append(f'<text x="{lab - 8}" y="{y + row_h - 8}" text-anchor="end">{parts.esc(label)}</text>')
    return (f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="AUROC per statistic">'
            + "".join(g) + "</svg>")


def _null_chart(ctx, N) -> tuple[str, list[str]]:
    """Where each slide's observed primary statistic falls among its own null values (per null kind and group).
    Reads out/phase1/nulls/<slide>.npz (observed, shuffle, iaaft, phase; column 0 = primary). Returns the SVG and
    any disagreement between the exceedance drawn here and the rate in results.json."""
    root = ctx["root"]
    g = pd.read_csv(root / "phase1_groups.csv")
    pct = float(N.value(C1 + "NULL_PERCENTILE"))
    kinds = [("shuffle", "label shuffle (test 3)", "test3_shuffle"), ("iaaft", "IAAFT (test 4)", "test4_iaaft"),
             ("phase", "plain phase (alongside)", "test4_plain_phase")]
    groups = ["nodular", "control", "non_nodular_fibrosis"]
    w, lab, row_h, top = 720, 260, 26, 28
    x = lambda q: lab + q / 100 * (w - lab - 60)  # noqa: E731
    rows, mism = [], []
    y = top
    for kind, kind_label, key in kinds:
        for grp in groups:
            qs, ex = [], []
            for s in g.loc[g["group"] == grp, "slide"]:
                z = np.load(root / "out" / "phase1" / "nulls" / f"{s}.npz")
                obs, null = z["observed"][0], z[kind][:, 0]
                qs.append(100 * float((null < obs).mean()))
                ex.append(bool(obs > np.percentile(null, pct)))
            rate = N.value(R1 + f"{key}.{grp}.rate")
            if rate is not None and abs(np.mean(ex) - rate) > 1e-9:
                mism.append(f"{key} {grp}: drawn {np.mean(ex):.3f}, results.json {rate:.3f}")
            pts = "".join(f'<circle cx="{x(q):.1f}" cy="{y + row_h / 2 + ((k * 0.618) % 1 - 0.5) * 10:.1f}" r="2.6" '
                          f'class="{"pt-ex" if e else "pt"}"/>' for k, (q, e) in enumerate(zip(qs, ex)))
            rows.append(f'<text x="{lab - 8}" y="{y + row_h / 2 + 4}" text-anchor="end">{kind_label}, '
                        f'{GROUP_LABEL[grp]}</text>{pts}'
                        + N.svg_text(R1 + f"{key}.{grp}.rate", "{:.0%}", w - 50, y + row_h / 2 + 4))
            y += row_h
        y += 8
    grid = "".join(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 4}" y2="{y}"/>'
                   f'<text class="tick" x="{x(t):.1f}" y="{top - 10}" text-anchor="middle">{t}</text>'
                   for t in (0, 25, 50, 75, 100))
    thr = (f'<line class="chance" x1="{x(pct):.1f}" x2="{x(pct):.1f}" y1="{top - 4}" y2="{y}"/>'
           f'<text class="tick" x="{w - 50}" y="{top - 10}">above</text>')
    svg = (f'<svg class="chart" viewBox="0 0 {w} {y + 6}" role="img" aria-label="observed statistic within its '
           f'nulls">{grid}{thr}{"".join(rows)}</svg>')
    return svg, mism


def _dose_chart(ctx, N) -> tuple[str, list[str]]:
    """Primary statistic per slide over the ordinal stages (out/phase1/stats, phase1_ordinal.csv include), with the
    stage medians of results.json. Points are display; the medians are the tagged numbers."""
    root = ctx["root"]
    s = pd.concat(pd.read_csv(f) for f in sorted((root / "out/phase1/stats").glob("stats_*.csv"))).set_index("slide")
    o = pd.read_csv(root / "phase1_ordinal.csv")
    od = o[o["include"]].join(s[["primary"]], on="slide").dropna(subset=["primary"])
    stages = sorted(od["stage"].unique())
    ymax = float(np.quantile(od["primary"], 0.995)) * 1.05
    w, h, left, top, bottom = 720, 300, 60, 16, 40
    cw = (w - left - 20) / len(stages)
    yy = lambda v: top + (1 - min(v, ymax) / ymax) * (h - top - bottom)  # noqa: E731
    g, mism = [], []
    for t in np.linspace(0, ymax, 5):
        g.append(f'<line class="grid" x1="{left}" x2="{w - 20}" y1="{yy(t):.1f}" y2="{yy(t):.1f}"/>'
                 f'<text class="tick" x="{left - 6}" y="{yy(t) + 4:.1f}" text-anchor="end">{t:.2f}</text>')
    for i, st in enumerate(stages):
        cx = left + cw * (i + 0.5)
        v = od.loc[od["stage"] == st, "primary"].to_numpy()
        for k, val in enumerate(v):
            g.append(f'<circle class="pt" cx="{cx + ((k * 0.618) % 1 - 0.5) * cw * 0.6:.1f}" cy="{yy(val):.1f}" '
                     f'r="2"/>')
        key = f"test6.median_per_stage.{st:.1f}"
        med = N.value(R1 + key)
        if med is not None:
            if abs(float(np.median(v)) - med) > 1e-9:
                mism.append(f"stage {st}: drawn median {np.median(v):.4f}, results.json {med:.4f}")
            g.append(f'<line class="median" x1="{cx - cw * 0.35:.1f}" x2="{cx + cw * 0.35:.1f}" y1="{yy(med):.1f}" '
                     f'y2="{yy(med):.1f}"/>')
            g.append(N.svg_text(R1 + key, "{:.3f}", f"{cx + cw * 0.37:.1f}", f"{yy(med) + 4:.1f}"))
        g.append(f'<text x="{cx:.1f}" y="{h - 18}" text-anchor="middle">stage {st:g}</text>')
        g.append(N.svg_text(R1 + f"test6.n_per_stage.{st:.1f}", "n = {:d}", f"{cx:.1f}", h - 4, cls="tick",
                            anchor="middle"))
    svg = (f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="primary statistic by stage">'
           + "".join(g) + "</svg>")
    return svg, mism


def results(ctx) -> str:
    N = _N(ctx)
    r = R1
    main_rows = [
        ["1 Detection", f"AUROC {_ci(N, r + 'test1.primary.')}; best baseline (composition vector, CV) "
                        f"{N(r + 'test1.best_baseline.auroc', '{:.2f}')}",
         "CI excludes 0.5 and point ≥ best baseline", N.chip(r + "test1.pass")],
        ["2 Beyond composition", f"CV AUROC {N(r + 'test2.cv_auroc_base', '{:.3f}')} → "
                                 f"{N(r + 'test2.cv_auroc_with_primary', '{:.3f}')} (Δ {N(r + 'test2.delta', '{:.3f}')}); "
                                 f"LRT p = {N(r + 'test2.p', '{:.2f}')}",
         "Δ &gt; 0 and p &lt; 0.01", N.chip(r + "test2.pass")],
        ["3 Label-shuffle null", f"above the 95th percentile in {N(r + 'test3_shuffle.nodular.rate', '{:.0%}')} of "
                                 f"nodular, {N(r + 'test3_shuffle.control.rate', '{:.0%}')} of control slides",
         "nodular ≥ 67%, control ≤ 50% of that", N.chip(r + "test3_shuffle.pass")],
        ["4 IAAFT null", f"{N(r + 'test4_iaaft.nodular.rate', '{:.0%}')} of nodular, "
                         f"{N(r + 'test4_iaaft.control.rate', '{:.0%}')} of control slides (plain phase null: "
                         f"{N(r + 'test4_plain_phase.nodular.rate', '{:.0%}')} and "
                         f"{N(r + 'test4_plain_phase.control.rate', '{:.0%}')})",
         "as test 3", N.chip(r + "test4_iaaft.pass")],
        ["5 Specificity", f"median {N(r + 'test5.nodular.median_primary', '{:.3f}')} nodular vs "
                          f"{N(r + 'test5.non_nodular_fibrosis.median_primary', '{:.3f}')} non-nodular "
                          f"(n = {N(r + 'test5.non_nodular_fibrosis.n', '{:d}')}); adjusted for the global share "
                          f"{N(r + 'test5.nodular.median_adjusted', '{:.4f}')} vs "
                          f"{N(r + 'test5.non_nodular_fibrosis.median_adjusted', '{:.4f}')}",
         "none (descriptive; contrast group pending the stage-3 recheck)", '<span class="chip na">n/a</span>'],
        ["6 Dose-response", f"medians non-decreasing ({N.chip(r + 'test6.medians_non_decreasing', 'yes', 'no')}); "
                            f"JT p = {N(r + 'test6.p_jt_one_sided', '{:.1g}')}; Spearman ρ "
                            f"{N(r + 'test6.spearman', '{:.2f}')}; adjusted ρ {N(r + 'test6.spearman_adjusted', '{:.2f}')}, "
                            f"p = {N(r + 'test6.p_spearman_adjusted_one_sided', '{:.2f}')}",
         "both p &lt; 0.05 and medians non-decreasing", N.chip(r + "test6.pass")],
        ["7 Persistence vs fixed threshold", f"test 1 AUROC: islands {N(r + 'test1.baselines.n_islands_per_mm2', '{:.2f}')} "
                                             f"vs primary {N(r + 'test1.primary.auroc', '{:.2f}')}; test 6 ρ: islands "
                                             f"{N(r + 'test7.test6.sigma100_bin50.n_islands_per_mm2', '{:.2f}')} vs primary "
                                             f"{N(r + 'test7.test6.sigma100_bin50.primary', '{:.2f}')}",
         "descriptive: the threshold count beats persistence", '<span class="chip na">n/a</span>'],
        ["8 Negative control (density field)", f"test 1 AUROC {_ci(N, r + 'test8.test1.')}; test 2 LRT p = "
                                               f"{N(r + 'test8.test2.p', '{:.2f}')}",
         "descriptive: the primary does no better than the density field", '<span class="chip na">n/a</span>'],
    ]
    base_keys = list((N.value(r + "test1.baselines") or {}).keys())
    bars = ([("primary statistic", r + "test1.primary.auroc", True),
             ("secondary (count ≥ τ)", r + "test1.secondary_n_ge_tau.auroc", True),
             ("density field H1 (test 8)", r + "test8.test1.auroc", True)]
            + sorted([(BASELINE_LABEL.get(k, k), r + f"test1.baselines_orientation_free.{k}", False)
                      for k in base_keys], key=lambda t: -(N.value(t[1]) or 0)))
    null_svg, null_mism = _null_chart(ctx, N)
    dose_svg, dose_mism = _dose_chart(ctx, N)
    mism = null_mism + dose_mism
    prim = N.value(r + "test1.primary.auroc")
    free = N.value(r + "test1.baselines_orientation_free") or {}
    below = [BASELINE_LABEL.get(k, k) for k, v in free.items() if v <= prim]
    above = ("Every baseline scores above the primary statistic" if not below
             else "Only " + _join(below) + " score at or below the primary statistic")
    iaaft_none = all(N.value(r + f"test4_iaaft.{g}.rate") == 0 for g in ("nodular", "control", "non_nodular_fibrosis"))
    iaaft_txt = ("no slide of any group stands out" if iaaft_none
                 else "the exceedance rates are those in the table above")
    t7_rows = {"sigma100_bin50": "as run", "sigma50": "σ 50 µm", "sigma150": "σ 150 µm", "bin25": "bin 25 µm",
               "bin75": "bin 75 µm"}
    prim_col = {"sigma100_bin50": "primary"}
    isl_col = {"sigma100_bin50": "n_islands_per_mm2"}
    lost = []
    for name, lab in t7_rows.items():
        pc, ic = prim_col.get(name, f"primary_{name}"), isl_col.get(name, f"islands_{name}")
        for test, what in (("test1", "AUROC"), ("test6", "ρ")):
            pv, iv = N.value(r + f"test7.{test}.{name}.{pc}"), N.value(r + f"test7.{test}.{name}.{ic}")
            if pv is not None and iv is not None and pv >= iv:
                lost.append(f"{what} at {lab}")
    t7_txt = ("the fixed-threshold island count beats the primary statistic in every variant, for both tests"
              if not lost else "the fixed-threshold island count beats the primary statistic in every variant except "
              + _join(lost) + ", where the primary is at least as high")
    mism_html = (f'<p class="note missing">The figures disagree with results.json: {parts.esc("; ".join(mism))}.</p>'
                 if mism else "")
    t7 = []
    for name, cols, label in [("sigma100_bin50", ("primary", "secondary_n_ge_tau", "n_islands_per_mm2"), "as run (σ 100, bin 50)"),
                              ("sigma50", ("primary_sigma50", "secondary_sigma50", "islands_sigma50"), "σ 50 µm"),
                              ("sigma150", ("primary_sigma150", "secondary_sigma150", "islands_sigma150"), "σ 150 µm"),
                              ("bin25", ("primary_bin25", "secondary_bin25", "islands_bin25"), "bin 25 µm"),
                              ("bin75", ("primary_bin75", "secondary_bin75", "islands_bin75"), "bin 75 µm")]:
        t7.append([label] + [N(r + f"test7.test1.{name}.{c}", "{:.2f}") for c in cols]
                  + [N(r + f"test7.test6.{name}.{c}", "{:.2f}") for c in cols])
    robust = [
        ["primary, boundary-touching classes removed", _ci(N, r + "test1.primary_no_boundary.")],
        ["primary, nodular slides with a complete nodule only (and their controls)",
         _ci(N, r + "test1.primary_complete_nodule_only.")],
        ["secondary (count ≥ τ per mm²)", _ci(N, r + "test1.secondary_n_ge_tau.")],
        ["test 2 with age bracket as a covariate", f"LRT p = {N(r + 'test2.sensitivity_with_age_bracket.p', '{:.2f}')}"],
    ]
    return f"""
<p>Every criterion is applied as fixed in section 1. Overall: {N.chip(r + 'go', 'GO', 'NO-GO')}.</p>
{_tbl(["Test", "Result", "Criterion", "Pass"], main_rows, "Tests 1–8 on the primary statistic (out/phase1/results.json).")}
<h3>Detection: the statistic against the baselines</h3>
{_auroc_chart(N, bars)}
<p class="note">AUROC, nodular against matched controls ({N(r + 'n.nodular', '{:d}')} v {N(r + 'n.control', '{:d}')}).
Dark bars: the persistence statistics; light bars: baselines in their better orientation, which is how test 1
compares them. "CV" marks multivariable baselines scored out of fold. {above}; the secondary statistic ({N(r + 'test1.secondary_n_ge_tau.auroc', '{:.2f}')}) also falls
below the best baseline, so Phase 1 would fail even with the secondary statistic as primary.</p>
<h3>Null distributions (tests 3 and 4)</h3>
{null_svg}
<p class="note">Each dot is one slide: the share of its own null values (label shuffles, IAAFT surrogates or plain
phase surrogates of the primary statistic) below its observed value. Dashed line: the
{N(C1 + 'NULL_PERCENTILE', '{:d}')}th percentile; filled dots exceed it. Right: the exceedance rate from
results.json. Nodular slides sit above their label-shuffle nulls, so the stroma is spatially clustered; against
IAAFT surrogates, which keep the spectrum and the values, {iaaft_txt}.</p>
<h3>Dose-response (test 6)</h3>
{dose_svg}
<p class="note">Primary statistic per slide of the ordinal series (y axis cut at the 99.5th percentile); lines and
numbers: stage medians from results.json. The raw trend is clear (JT p = {N(r + 'test6.p_jt_one_sided', '{:.1g}')},
Spearman p = {N(r + 'test6.p_spearman_one_sided', '{:.1g}')}); after adjusting for the global stromal + immune share
and Hardy scale it is gone (ρ = {N(r + 'test6.spearman_adjusted', '{:.2f}')}).</p>
{mism_html}
<h3>Sensitivity analyses</h3>
{_tbl(["Variant", "AUROC primary", "AUROC secondary", "AUROC islands", "ρ primary", "ρ secondary", "ρ islands"], t7,
      "Test 7: test 1 AUROC and test 6 Spearman ρ (raw) under ±50% bandwidth and bin size.")}
{_tbl(["Variant", "Result"], robust, "Other sensitivity analyses recorded in results.json.")}
<p>The primary statistic depends strongly on the bandwidth (AUROC
{N(r + 'test7.test1.sigma50.primary_sigma50', '{:.2f}')} at σ 50 µm, {N(r + 'test7.test1.sigma150.primary_sigma150', '{:.2f}')}
at σ 150 µm); {t7_txt}.</p>
<h3>Why it failed (exploratory reading, from phase1_report.md)</h3>
<p>These diagnostics were made after the result and change nothing in it.</p>
{_ul([
    "The primary statistic mostly measures how much stroma and infiltrate there is, not how it is arranged: adjusting "
    "for the global share removes the dose-response (test 6), and it adds nothing to a composition model (test 2). "
    "The Phase 1 write-up also reports a strong rank correlation with the global share across all slides; that value "
    "is not stored in a results file and is not repeated here. Total persistence sums many low-persistence classes "
    "whose number and height scale with the field's level and variance.",
    "The rings are no more than the field's autocorrelation and value distribution produce (test 4). The write-up adds "
    "exploratory comparisons against the IAAFT surrogates (for the count above τ, and real fields scoring below their "
    "surrogates for total persistence, partly an artefact of IAAFT's rank remapping adding fine-scale roughness); "
    "those numbers are not in a results file.",
    "The proxy: HistoPLUS has no collagen class, and one pathology note itself asks for a trichrome stain. Phase 1b "
    "tried a collagen-sensitive field (section 6).",
    f"Tissue size is probably not the limit: {N(GROUPS + 'count(group=nodular,complete_nodule_in_piece=yes)', '{:d}')} "
    f"of {N(r + 'n.nodular', '{:d}')} nodular slides hold a complete nodule. The write-up's enclosed-area and "
    "piece-size figures are not in a results file.",
    f"Simple per-cell neighbourhood and composition features already separate the groups almost perfectly "
    f"(neighbourhood KL {N(r + 'test1.baselines.nb_kl', '{:.2f}')}, composition vector "
    f"{N(r + 'test1.baselines.composition_vector_cv', '{:.2f}')}).",
])}
"""


# --- 5. contact sheet ---------------------------------------------------------------------------------------------

def _he_img(path: Path, slide: str) -> str:
    """The cached H&E thumbnail, re-encoded as JPEG (quality 82) to keep the report small."""
    from PIL import Image

    if not path.exists():
        return f'<div class="no-ref">H&amp;E thumbnail {parts.NOT_RECORDED} ({parts.esc(path.name)} missing)</div>'
    im = Image.open(path).convert("RGB")
    buf = BytesIO()
    im.save(buf, "JPEG", quality=82, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return (f'<img class="he" src="data:image/jpeg;base64,{b64}" width="{HE_WIDTH}" '
            f'alt="H&amp;E {parts.esc(slide)}">')


def contact_sheet(ctx) -> str:
    N = _N(ctx)
    root = ctx["root"]
    panel = ctx["panel"]
    viewer = root / "out" / "phase1" / "viewer"
    blocks = []
    for grp in ["nodular", "non_nodular_fibrosis", "control"]:
        sub = panel[panel["group"] == grp].sort_values("order")
        blocks.append(f'<h3>{GROUP_LABEL[grp].capitalize()} ({N(PANEL + f"count(group={grp})", "{:d}")} slides)</h3>')
        for _, row in sub.iterrows():
            slide = row["slide"]
            fj = viewer / slide / "fields.json"
            if not fj.exists():
                blocks.append(f'<div class="contact"><h4>{parts.esc(slide)}</h4>{parts.missing_html()}</div>')
                continue
            entries = {e["name"]: e for e in json.loads(fj.read_text())["fields"]}
            maps = "".join(parts.map_pair(viewer / slide / f"{name}.png", entries[name], MAP_WIDTH, slide=slide,
                                          stage=row["stage"], fold=None, base=ctx["base"], viewer_run="phase1",
                                          viewer_start="bash start_phase1_viewer.sh")
                           for name in ("stromal_immune_frac", "h1_region_pers") if name in entries)
            he = _he_img(root / "out" / "report_cache" / f"he_{slide}.png", slide)
            blocks.append(f'<div class="contact"><h4>{parts.esc(slide)} · {GROUP_LABEL[grp]} · stage '
                          f'{parts.esc(row["stage"])}</h4>{he}{maps}</div>')
    return f"""
<p>The prompt (4.6) asks for the stromal-fraction field and the regions of the most persistent classes on 10 nodular,
5 non-nodular fibrosis and 10 control slides. The panel (<code>report/panel_phase1.csv</code>) was drawn at random
within each group of <code>phase1_groups.csv</code> with seed {N('report/panel.py#SEED_PHASE1', '{:d}')}
(<code>report/panel.py</code>), before any figure of this report was made, and is never re-drawn:
{N(PANEL + 'count(group=nodular)', '{:d}')} nodular, all {N(PANEL + 'count(group=non_nodular_fibrosis)', '{:d}')}
non-nodular fibrosis slides (only {N(GROUPS + 'count(group=non_nodular_fibrosis)', '{:d}')} exist) and
{N(PANEL + 'count(group=control)', '{:d}')} controls. The development slides are not in the groups, so not in the
panel.</p>
<p>For each slide: the H&amp;E thumbnail, then two layers, each with cohort scaling (2nd–98th percentile over the
{N(VIEWER_SLIDES + 'count()', '{:d}')} Phase 1 slides with stored classes, comparable across slides) and slide
scaling (the slide's own 2nd–98th percentile, for contrast):</p>
{_ul([
    "<code>stromal_immune_frac</code>: the Phase 1 field (magma).",
    "<code>h1_region_pers</code>: for each bin, the persistence of the most persistent finite H1 class whose enclosed "
    "region (the parenchyma island at the class's death) holds it; empty outside every region (viridis). Bright "
    "regions are the nodules the primary statistic counts most.",
])}
<p>These layers were recomputed for display with the frozen Phase 1 settings; the recomputed classes match the stored
ones on every slide (section 7). The "view in viewer" links open the same slide, layer and scaling in the viewer on
port {P1_PORT} (start command in the header and in appendix A).</p>
<p><strong>What the maps show</strong> (the report builder's reading of four panel slides, two nodular and two
controls; exploratory, not a test, so look at all of them). In nodular slides the field traces the septa seen in the
H&amp;E as rings around nodules, and many nodules are filled by an H1 region. In controls the field is low with bright
spots at vessels, the capsule and other connective tissue, and the region layer still covers much of the parenchyma
with many small, low-persistence regions: the total persistence of the primary statistic adds these up in every
slide. Slide scaling stretches each slide to its own range, so controls can look as structured as nodular slides
there; compare slides in cohort scaling.</p>
{"".join(blocks)}
"""


def _below_list(N, base, src_key) -> str:
    """The baselines (orientation-free AUROC) above the value at R1B + src_key, best first, each tagged."""
    v = N.value(R1B + src_key)
    free = N.value(base + "test1.baselines") or {}
    above = sorted(((k, max(x, 1 - x)) for k, x in free.items() if max(x, 1 - x) > v), key=lambda t: -t[1])
    if not above:
        return "no baseline"
    items = [f"{BASELINE_LABEL.get(k, k)} ({N(base + f'test1.baselines.{k}', '{:.2f}')})" for k, _ in above]
    return "these baselines: " + _join(items)


# --- 6. Phase 1b --------------------------------------------------------------------------------------------------

def phase1b(ctx) -> str:
    N = _N(ctx)
    R = R1B

    def both(key, fmt):
        return [N(R + f"raw.{key}", fmt), N(R + f"rank.{key}", fmt)]

    rows = [
        ["1 Detection AUROC (95% CI)", _ci(N, R + "raw.test1.primary."), _ci(N, R + "rank.test1.primary.")],
        ["1 pass", N.chip(R + "raw.test1.pass"), N.chip(R + "rank.test1.pass")],
        ["Best baseline", f"composition vector {N(R + 'raw.test1.best_baseline.auroc', '{:.2f}')}",
         f"composition vector {N(R + 'rank.test1.best_baseline.auroc', '{:.2f}')}"],
        ["2 ΔCV AUROC; LRT p", f"{N(R + 'raw.test2.delta', '{:.3f}')}; p = {N(R + 'raw.test2.p', '{:.2f}')}",
         f"{N(R + 'rank.test2.delta', '{:.3f}')}; p = {N(R + 'rank.test2.p', '{:.2f}')}"],
        ["2 pass", N.chip(R + "raw.test2.pass"), N.chip(R + "rank.test2.pass")],
        ["3 Tile-shuffle null: nodular / control above", *[
            f"{N(R + f'{v}.test3_tile_shuffle.nodular.rate', '{:.0%}')} / "
            f"{N(R + f'{v}.test3_tile_shuffle.control.rate', '{:.0%}')}" for v in ("raw", "rank")]],
        ["3 pass", N.chip(R + "raw.test3_tile_shuffle.pass"), N.chip(R + "rank.test3_tile_shuffle.pass")],
        ["4 IAAFT null: nodular / control above", *[
            f"{N(R + f'{v}.test4_iaaft.nodular.rate', '{:.0%}')} / {N(R + f'{v}.test4_iaaft.control.rate', '{:.0%}')}"
            for v in ("raw", "rank")]],
        ["4 pass", N.chip(R + "raw.test4_iaaft.pass"), N.chip(R + "rank.test4_iaaft.pass")],
        ["5 Median nodular / non-nodular (descriptive)", *[
            f"{N(R + f'{v}.test5.nodular.median', '{:.3f}')} / {N(R + f'{v}.test5.non_nodular_fibrosis.median', '{:.3f}')}"
            for v in ("raw", "rank")]],
        ["6 Medians non-decreasing", N.chip(R + "raw.test6.medians_non_decreasing", "yes", "no"),
         N.chip(R + "rank.test6.medians_non_decreasing", "yes", "no")],
        ["6 JT p; adjusted ρ, p", *[
            f"{N(R + f'{v}.test6.p_jt_one_sided', '{:.2g}')}; {N(R + f'{v}.test6.spearman_adjusted', '{:.2f}')}, "
            f"p = {N(R + f'{v}.test6.p_spearman_adjusted_one_sided', '{:.3f}')}" for v in ("raw", "rank")]],
        ["6 pass", N.chip(R + "raw.test6.pass"), N.chip(R + "rank.test6.pass")],
        ["7 AUROC primary, smoothing 0 / 1 / 2 tiles", *[
            " / ".join(N(R + f"{v}.test7.sigma{s}.primary", "{:.2f}") for s in (0, 1, 2)) for v in ("raw", "rank")]],
        ["7 AUROC secondary, smoothing 0 / 1 / 2 tiles", *[
            " / ".join(N(R + f"{v}.test7.sigma{s}.secondary", "{:.2f}") for s in (0, 1, 2)) for v in ("raw", "rank")]],
        ["8 Density field (unchanged from Phase 1): AUROC", N(R + "raw.test8.test1.auroc", "{:.2f}"),
         N(R + "rank.test8.test1.auroc", "{:.2f}")],
        ["Duality check (Spearman)", *both("duality_spearman", "{:.3f}")],
        ["Go / no-go", N.chip(R + "raw.go", "GO", "NO-GO"), N.chip(R + "rank.go", "GO", "NO-GO")],
    ]
    dev_rows = [[v,
                 N(DEV1B + f"{v}.dev_auroc_by_sigma.0.0", "{:.2f}"), N(DEV1B + f"{v}.dev_auroc_by_sigma.1.0", "{:.2f}"),
                 N(DEV1B + f"{v}.sigma_tiles", "{:g}"), N(DEV1B + f"{v}.tau", "{:.4f}"),
                 N(DEV1B + f"{v}.island_threshold", "{:.3f}")] for v in ("raw", "rank")]
    return f"""
<p>Phase 1b is a second attempt on the same cohort, after Phase 1 failed, and is reported as such: its p-values are
not corrected for the earlier attempt. Plan: <code>phase1b_plan.md</code>; settings fixed before any test:
<code>phase1b_config.py</code>.</p>
<h3>Field and setup</h3>
{_ul([
    "Field: the histopath pipeline's precomputed similarity of each 226 px (112 µm) tile to six scar prompts "
    "(<code>Hepatic fibrosis</code>, <code>Portal tract fibrosis</code>, <code>Fibrosis</code>, <code>Dense connective "
    "tissue</code>, <code>Extracellular matrix</code>, <code>Stromal fibrosis</code>), OmiCLIP, averaged "
    f"(<code>{parts.esc(N.value(C1B + 'CANDIDATE'))}</code>). No model was run.",
    "Who chose it: the agent, from a development-set sanity table, before any persistence was computed (Simon was "
    "away and delegated the choice; reasons in <code>phase1b_config.py</code>).",
    "Two versions, each with its own go/no-go, neither preferred after the fact: <strong>raw</strong> tile scores, and "
    "<strong>rank</strong>-normalised scores (each slide's tiles replaced by their quantiles), so that the field carries "
    "arrangement, not amount; the amount stays in the composition covariates of test 2.",
    "Each tissue piece is its own tile lattice; persistence is summed over pieces per mm² of tissue. Test 3 shuffles "
    f"tile scores within each piece ({N(C1B + 'N_NULL', '{:d}')} per slide, as the IAAFT nulls), since tiles have no "
    "cell labels.",
    "Everything else as in Phase 1: groups, development set, tests, go/no-go readings, IAAFT for test 4. Baselines as "
    "in Phase 1 plus the Phase 1 primary statistic, the VLM field's slide mean and its Moran's I.",
])}
<h3>Parameters chosen on the development set</h3>
{_tbl(["Version", "dev AUROC, σ 0", "dev AUROC, σ 1 tile", "σ chosen (tiles)", "τ", "island threshold"], dev_rows,
      f"out/phase1b/dev_choice.json: the larger dev AUROC ({N(DEV + 'count(group=nodular)', '{:d}')} v "
      f"{N(DEV + 'count(group=control)', '{:d}')} slides) of the primary statistic picks the smoothing; ties go to "
      "1 tile.")}
<h3>Results</h3>
{_tbl(["", "Raw", "Rank-normalised"], rows, "Phase 1b tests on the primary statistic (out/phase1b/results.json).")}
<h3>Reading</h3>
{_ul([
    f"The VLM scar score does see fibrosis: its slide mean gives AUROC "
    f"{N(R + 'raw.test1.baselines.vlm_mean_raw', '{:.2f}')}, its spatial clustering (Moran's I) "
    f"{N(R + 'raw.test1.baselines.vlm_morans_i', '{:.2f}')}.",
    f"Its ring persistence does not. Raw, it detects nodular slides worse than the Phase 1 cell field "
    f"({N(R + 'raw.test1.primary.auroc', '{:.2f}')} vs {N(R + 'raw.test1.baselines.phase1_primary', '{:.2f}')}). "
    f"With the amount removed by rank normalisation, nodular slides have less ring persistence than controls "
    f"(AUROC {N(R + 'rank.test1.primary.auroc', '{:.2f}')}).",
    "The unsmoothed tile field is rough, so total persistence mostly sums small loops. Shuffled tiles produce more of "
    "them (test 3), IAAFT surrogates fewer, for controls as well as nodular slides (test 4).",
    f"Pre-specified sensitivity (test 7, not part of the go/no-go): smoothing by 2 tiles raises the raw AUROC to "
    f"{N(R + 'raw.test7.sigma2.primary', '{:.2f}')} (secondary {N(R + 'raw.test7.sigma2.secondary', '{:.2f}')}), "
    f"still below {_below_list(N, R + 'raw.', 'raw.test7.sigma2.secondary')}; it would not pass test 1 either.",
    "Conclusion: neither the cell-derived field (Phase 1) nor this collagen-sensitive VLM field yields a ring structure "
    "that tells nodular cirrhosis apart beyond composition.",
])}
<h3>A fix found on the way</h3>
<p>The duality check had a bug: an empty pocket inside the tissue added one very long H0 bar, the dual of the capped
H1 ring around the pocket, which the H1 side already leaves out. Phase 1b's checks use the fixed code (table above).
Phase 1's check was rerun with the fix (<code>phase1_dual_recheck.py</code>, <code>out/phase1/dual/</code>); the
Phase 1b write-up reports near-perfect agreement after the fix, but that summary value is not stored in a results file,
and <code>out/phase1/results.json</code> still holds the pre-fix value shown in section 3. No primary statistic or test
result changed.</p>
<h3>Caveats</h3>
{_ul(["A second attempt on the same cohort.",
      "The prompts are generic, not liver-specific (liver-specific prompts would need the text encoders).",
      "At 112 µm a tile is wider than a thin septum, so a scar score describes the tile's content."])}
"""


# --- 7. known issues ----------------------------------------------------------------------------------------------

def known_issues(ctx) -> str:
    N = _N(ctx)
    return _ul([
        f"<strong>Non-nodular fibrosis: {N(GROUPS + 'count(group=non_nodular_fibrosis)', '{:d}')} slides, not 5.</strong> "
        "The prompt's contact sheet asks for 5; the reviewed table yields only these. They are all in the contact sheet, "
        "and test 5 on them is descriptive.",
        f"<strong>Display maps are recomputed, for display only.</strong> Phase 1 stored each slide's H1 classes but not "
        f"its field or regions. <code>phase1_display.py</code> recomputed both with the frozen settings for the "
        f"{N(CHECK + 'count()', '{:d}')} slides with stored classes and compared the recomputed classes with the stored "
        f"ones (<code>out/phase1/display_check.csv</code>): the class count matches on "
        f"{N(CHECK + 'count(n_classes_stored==n_classes_recomputed)', '{:d}')} of {N(CHECK + 'count()', '{:d}')} slides, "
        f"the largest absolute persistence difference is {N(CHECK + 'max(max_abs_persistence_diff)', '{:g}')} (identical "
        f"at float32), and {N(CHECK + 'count(error=*)', '{:d}')} slides raised an error. No statistic was recomputed or "
        "changed.",
        f"<strong>Test 5 is incomplete.</strong> The contrast group awaits Simon's recheck of the "
        f"{N(REVIEWED + 'count(fibrosis_stage_reviewed=3,architecture_reviewed=nodular)', '{:d}')} stage-3 slides "
        "reviewed as nodular that, by his reading, show no nodules; the same slides are left out of the ordinal series.",
        "<strong>Not run:</strong> the prompt's sensitivity analysis with the quality exclusions lifted (4.1); the "
        "distribution of enclosed nodule areas as a reported secondary statistic (4.3; per-slide medians exist in "
        "<code>out/phase1/stats/</code>, no group result); the colocalization-excess slide mean as a baseline (it needs "
        "a cohort-wide fit).",
        f"<strong>Matching is not exact for every control:</strong> "
        f"{N(GROUPS + 'count(group=control,match_level=exact)', '{:d}')} of {N(R1 + 'n.control', '{:d}')} controls match "
        "on Hardy scale, sex and age bracket; the rest on Hardy scale with an adjacent age bracket or the other sex. Test 2 "
        "was repeated with age bracket as a covariate (section 4).",
        "<strong>The field differs from the prompt's literal proxy</strong> (stromal + immune instead of stromal), by "
        "Simon's choice on the development set, before any test.",
        "<strong>Duality value in results.json is the pre-fix one</strong>; the fixed recheck's summary is not stored in a "
        "results file (section 6).",
        "<strong>The old 118-slide holdout</strong> of the earlier cell-type study overlaps the Phase 1 groups. Phase 0 "
        "proposed ignoring it in Phase 1, since it had already been scored; the overlap is not recorded in a results file.",
        "<strong>Code provenance and compute.</strong> The code as it was at run time was not recorded; the reproduce "
        "blocks cite the commit this report was built from and the settings that select each run. Run times are not "
        "recorded for Phase 1 or Phase 1b (run_metadata.json).",
        "<strong>Phase 1b</strong> is a second attempt on the same cohort, with a field the agent chose, generic prompts "
        "and tiles wider than thin septa.",
        "<strong>Exploratory diagnostics</strong> in section 4 (\"Why it failed\") and the smoothing results of Phase 1b "
        "were made after the results and are labelled as such.",
    ])


# --- A. reproducibility -------------------------------------------------------------------------------------------

def _installed() -> str:
    dists = sorted({(d.metadata["Name"] or "?").lower(): d.version for d in importlib.metadata.distributions()}.items())
    return "\n".join(f"{n}=={v}" for n, v in dists)


_LOG_RE = r"^{step}_(\d+)(?:_\d+)?\.out$"


def _log_jobs(root: Path, steps: list[str]) -> dict:
    """Slurm job IDs per step, read from the log file names logs/<step>_<jobid>[_<task>].out (the sbatch -o
    patterns); "not recorded" when no log of that step exists."""
    names = [p.name for p in (Path(root) / "logs").glob("*.out")]
    out = {}
    for step in steps:
        rx = re.compile(_LOG_RE.format(step=re.escape(step)))
        ids = sorted({m.group(1) for n in names if (m := rx.match(n))}, key=int)
        out[step] = ", ".join(ids) if ids else parts.NOT_RECORDED
    return out


def _log_hours(root: Path, steps: list[str]) -> str | None:
    """Compute hours of each step's last job, summed from the {"seconds": ...} JSON lines its tasks printed to
    logs/<step>_<jobid>[_<task>].out (wall clock per task); a step without such lines is "not recorded". None when no
    step recorded any."""
    logs = list((Path(root) / "logs").glob("*.out"))
    out, any_known = [], False
    for step in steps:
        rx = re.compile(_LOG_RE.format(step=re.escape(step)))
        by_job: dict = {}
        for f in logs:
            if m := rx.match(f.name):
                by_job.setdefault(m.group(1), []).append(f)
        secs, n_tasks = [], 0
        if by_job:
            last = max(by_job, key=int)
            n_tasks = len(by_job[last])
            for f in by_job[last]:
                for line in f.read_text(errors="replace").splitlines():
                    if line.startswith("{") and '"seconds"' in line:
                        try:
                            v = json.loads(line).get("seconds")
                        except ValueError:
                            continue
                        if isinstance(v, (int, float)):
                            secs.append(float(v))
        if secs:
            any_known = True
            out.append(f"{step}: {sum(secs) / 3600:.2f} h over {len(secs)} of {n_tasks} task"
                       f"{'' if n_tasks == 1 else 's'} of job {last}")
        else:
            out.append(f"{step}: {parts.NOT_RECORDED}")
    if not any_known:
        return None
    return "; ".join(out) + " (summed from the \"seconds\" lines in logs/)"

def _sbatch_hw(root: Path, steps: list[str]) -> dict:
    """Partition, CPUs and memory per step from the #SBATCH lines of <step>.sbatch."""
    out = {}
    for step in steps:
        f = Path(root) / f"{step}.sbatch"
        if not f.exists():
            out[step] = parts.NOT_RECORDED
            continue
        t = f.read_text()
        get = lambda pat: (m.group(1) if (m := re.search(pat, t, re.M)) else "?")  # noqa: E731
        out[step] = (f"CPU, partition {get(r'^#SBATCH\s+-p\s+(\S+)')}, {get(r'^#SBATCH\s+--cpus-per-task\s+(\S+)')} "
                     f"CPUs, {get(r'^#SBATCH\s+--mem\s+(\S+)')} per task")
    return out


P1_STEPS = ["phase1_threshold", "phase1_stats", "phase1_nulls", "phase1_alpha", "phase1_tests", "phase1_dual"]
P1B_STEPS = ["phase1b_dev", "phase1b_stats", "phase1b_nulls", "phase1b_tests"]
DISP_STEPS = ["phase1_display", "phase1_display_refs"]
UPSTREAM = [
    "Upstream steps, run before the above; their outputs are pinned by the SHA-256 values below: groups.py "
    "(phase1_groups.csv, phase1_ordinal.csv), dev_set.py (dev_set.csv), sbatch scar_fields.sbatch (candidate fields "
    "for the viewer) and sbatch sigma_sweep.sbatch (out/sigma_sweep/, the bandwidth choice).",
]
ORDER_NOTE = ("Order reconstructed from the inputs each step reads; the run order itself was not recorded. Job IDs "
              "below come from the log file names in logs/. A step with more than one job ID was rerun (Phase 1b "
              "stats and tests after the duality fix); the files in out/ are from the last run.")


def _run_meta(meta, prefix) -> dict:
    """run_metadata.json's entry for a phase, which is the W&B logging job, labelled as such."""
    rm = parts.run_metadata(meta, prefix)
    return {"W&B logging job (run_metadata.json)": (f"{', '.join(rm['job_ids'])} (hardware {rm['hardware']}; "
                                                    "it logged the aggregates, it is not a compute step)")
            if rm["job_ids"] else None,
            "hours": rm["hours"]}


def reproduce(ctx) -> str:
    N = _N(ctx)
    root, st, meta = ctx["root"], ctx["stamp"], ctx["meta"]
    commit = st.get("commit") or parts.NOT_RECORDED
    code_note = (f"{commit} (the commit this report was built from; the code as it was at run time was not recorded, "
                 "there is no rerun to verify equivalence)")
    splits = [_sha(root, "phase1_groups.csv"), _sha(root, "phase1_ordinal.csv"), _sha(root, "dev_set.csv")]
    labels = [_sha(root, "review/liver_cohort_review_reviewed.csv"), _sha(root, "liver_cohort_review.csv")]
    p1 = {
        "commit": code_note,
        "settings": config_values(root / "phase1_config.py"),
        "commands": [
            ORDER_NOTE, *UPSTREAM,
            "cd gtex-liver-topo-gnn  (all sbatch files cd there and use .venv/bin/python)",
            "sbatch phase1_threshold.sbatch   # phase1_run.py threshold -> out/phase1/morphometry_threshold.json",
            "sbatch phase1_stats.sbatch       # array 0-29: phase1_run.py stats TASK 30 -> out/phase1/stats, classes",
            "sbatch phase1_nulls.sbatch       # array 0-29: phase1_run.py nulls TASK 30 -> out/phase1/nulls",
            "sbatch phase1_alpha.sbatch       # array 0-29: phase1_alpha.py TASK 30 (PYTHONPATH=topocyte checkout)",
            "sbatch phase1_tests.sbatch       # phase1_tests.py -> out/phase1/results.json",
            "sbatch phase1_dual.sbatch        # array 0-29: phase1_dual_recheck.py TASK 30 -> out/phase1/dual (after the fix)",
            "sbatch phase1_wandb.sbatch       # aggregates to W&B (secrets/wandb.env)",
        ],
        "seeds": [N.value(C1 + "SEED")],
        "splits_sha256": splits,
        "label_sha256": labels,
        "job_ids": _log_jobs(root, P1_STEPS),
        "hardware": _sbatch_hw(root, P1_STEPS),
        **_run_meta(meta, "phase1/"),
        "wandb_group": _wandb_group(root / "phase1_wandb.py"),
        "outputs": ["out/phase1/results.json", "out/phase1/stats/", "out/phase1/classes/", "out/phase1/nulls/",
                    "out/phase1/alpha/", "out/phase1/dual/", "out/phase1/morphometry_threshold.json"],
    }
    p1b = {
        "commit": code_note,
        "settings": config_values(root / "phase1b_config.py"),
        "commands": [
            ORDER_NOTE,
            "cd gtex-liver-topo-gnn",
            "sbatch phase1b_dev.sbatch    # phase1b.py dev -> out/phase1b/dev_choice.json",
            "sbatch phase1b_stats.sbatch  # array 0-19: phase1b.py stats TASK 20",
            "sbatch phase1b_nulls.sbatch  # array 0-19: phase1b.py nulls TASK 20",
            "sbatch phase1b_tests.sbatch  # phase1b.py tests -> out/phase1b/results.json",
            "sbatch phase1b_wandb.sbatch",
        ],
        "seeds": [N.value(C1 + "SEED")],
        "splits_sha256": splits,
        "label_sha256": labels,
        "job_ids": _log_jobs(root, P1B_STEPS),
        "hardware": _sbatch_hw(root, P1B_STEPS),
        **_run_meta(meta, "phase1b/"),
        "wandb_group": _wandb_group(root / "phase1b_wandb.py"),
        "outputs": ["out/phase1b/results.json", "out/phase1b/dev_choice.json", "out/phase1b/stats/",
                    "out/phase1b/classes/", "out/phase1b/nulls/"],
    }
    disp = {
        "commit": code_note + "; the layers were computed after the Phase 1 run, for display only",
        "settings": {"PRIMARY_FIELD": N.value(C1 + "PRIMARY_FIELD"), "BIN_UM": N.value(C1 + "BIN_UM"),
                     "SIGMA_UM": N.value(C1 + "SIGMA_UM")},
        "commands": ["sbatch phase1_display.sbatch       # array 0-19: phase1_display.py run TASK 20",
                     "sbatch phase1_display_refs.sbatch  # phase1_display.py refs: cohort refs, display_check.csv, "
                     "viewer_slides.csv"],
        "seeds": None, "splits_sha256": None, "label_sha256": None,
        "job_ids": _log_jobs(root, DISP_STEPS), "hardware": _sbatch_hw(root, DISP_STEPS),
        "hours": _log_hours(root, DISP_STEPS), "wandb_group": None,
        "outputs": ["out/phase1/viewer/<slide>/{fields.json, stromal_immune_frac.png, h1_region_pers.png}",
                    "out/phase1/viewer/ref/", "out/phase1/display_check.csv", "out/phase1/viewer_slides.csv"],
    }
    req = (root / "requirements.txt").read_text() if (root / "requirements.txt").exists() else parts.NOT_RECORDED
    return f"""
<h3>Phase 1</h3>
{parts.reproduce_block(p1)}
<h3>Phase 1b</h3>
{parts.reproduce_block(p1b)}
<h3>Display layers of the contact sheet</h3>
{parts.reproduce_block(disp)}
<h3>Environment</h3>
<p>Study venv <code>gtex-liver-topo-gnn/.venv</code> (Python {parts.esc(sys.version.split()[0])} at build time),
pinned in <code>requirements.txt</code>; the alpha-filtration baseline imports topocyte from the checkout on
<code>PYTHONPATH</code>. The viewer runs in <code>gtex-liver-chromatic-domains/.venv</code>.</p>
<details><summary>requirements.txt</summary><pre>{parts.esc(req)}</pre></details>
<details><summary>Packages installed in the build venv (captured at build time)</summary>
<pre>{parts.esc(_installed())}</pre></details>
<h3>Data sources</h3>
{_ul([
    f"Cells: <code>/nobackup/lab_rendeiro/projects/topocyte/topocyte_data/gtex_tissues/liver/gtex_liver_cells.h5ad</code> "
    f"({N(CELLS + 'count()', '{:d}')} slides with cells).",
    "H&amp;E: <code>/nobackup/lab_rendeiro/projects/histopath/data/gtex/svs</code>.",
    "Phase 1b tile scores: <code>/nobackup/lab_rendeiro/projects/histopath/processed/histopathology/"
    "datasets_pq_h5ad/&lt;slide&gt;/omiclip_tiles_text_similarity.h5ad</code>.",
    f"Cohort and review: <code>liver_cohort_review.csv</code> ({N(COHORT + 'count()', '{:d}')} slides), "
    "<code>review/liver_cohort_review_reviewed.csv</code>.",
])}
<h3>Rebuild this report</h3>
<pre class="repro-cmd">cd gtex-liver-topo-gnn
../gtex-liver-chromatic-domains/.venv/bin/python report/thumbnails.py   # once: H&amp;E thumbnails -> out/report_cache/ (openslide)
sbatch report/build_report.sbatch phase1   # -> report_phase1.html; the log prints the size per section</pre>
<h3>Open the viewer on this report's layers</h3>
<pre class="repro-cmd">cd gtex-liver-topo-gnn && bash start_phase1_viewer.sh   # on the cluster: serves out/phase1/viewer on port {P1_PORT}
share-port {P1_PORT}                                         # on the login node; then run the command it prints on your laptop</pre>
<p>Then open <code>http://127.0.0.1:{P1_PORT}/</code>; the "view in viewer" links of section 5 point there.</p>
"""


SECTIONS = {
    "verdict": verdict, "question": question, "cohort": cohort, "methods": methods, "results": results,
    "contact-sheet": contact_sheet, "phase1b": phase1b, "known-issues": known_issues, "reproduce": reproduce,
}
