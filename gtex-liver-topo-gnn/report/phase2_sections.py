"""The sections of the Phase 2 report (learned filtrations: TOGL and GFL), spec 6.3. Each render function takes the
build context and returns the section body.

Every number from a results.json, a metrics table, the stripe check, the PCA archive, a config or run_metadata.json is
rendered through sources.Numbers (N(src) / N.chip(src) / N.svg_text(src)), which reads it from its file and tags it
with data-src and data-value; report/test_phase2_report.py checks each tag against the file. Numbers found in no file
are not written ("not recorded", or the claim is left out). Statements about the results ("the CI includes 0") are
generated from the same values. Prose is rewritten from togl_report.md (partly outdated: its compute line), the
module docstrings and the config comments; a decision criterion is called "fixed in advance" only where one of
those files records it.

Sections 4.1-4.4 are the one-way-edge runs. Their numbers and maps stay as they were, each table and figure caption
carries the label SUPERSEDED (test: test_superseded_sections_are_labelled).
"""
from __future__ import annotations

import base64
import json
import re
import sys
from io import BytesIO
from pathlib import Path


from report import parts
from report.phase1_sections import _installed, _ul, config_values
from report.sources import Numbers

R1C = "out/togl/results.json#"
R1F = "out/togl_fm/results.json#"
RSC = "out/togl_sym/results.json#"
RSF = "out/togl_fm_sym/results.json#"
DM1 = "out/togl_domain_metrics.csv#"
DMS = "out/togl_domain_metrics_sym.csv#"
ST1 = "out/togl_stripe_check.csv#"
STS = "out/togl_stripe_check_sym.csv#"
CT1 = "out/togl_fm/filtration_celltypes_summary.csv#"
CTS = "out/togl_fm_sym/filtration_celltypes_summary.csv#"
PCA = "out/togl_fm/pca.npz#"
RM = "report/run_metadata.json#"
CFG = "togl_config.py#"
SCORES = "out/scores.csv#"
GROUPS = "phase1_groups.csv#"
P1 = "out/phase1/results.json#"

STATUS = "exploratory (Phase 1 was NO-GO)"
SUP = '<strong class="superseded-tag">Superseded by 4.5 (one-way edges).</strong> '
MAP_W = 160
HE_W = 320
V1C, V1F, VS = "out/togl/viewer", "out/togl_fm/viewer", "out/togl_fm_sym/viewer"

MODEL = {
    "gin": "GIN", "togl": "GIN + TOGL", "control": "capacity control (TOGL layer, persistence 0)",
    "togl_regweak": "TOGL + regulariser v1, weak", "togl_regstrong": "TOGL + regulariser v1, strong",
    "control_regstrong": "capacity control + regulariser v1, strong", "togl_regv2": "TOGL + regulariser v2",
    "control_regv2": "capacity control + regulariser v2", "gfl": "GFL, H0 diagram readout",
    "gfl_values": "GFL control: values without connectivity", "gfl_h01": "GFL, H0 + H1 readout",
    "gfl_h1": "GFL, H1 readout only", "ridge_composition_phase1": "ridge: composition + Phase 1 statistic",
    "ridge_fm_mean": "ridge: slide-mean Virchow2 PCs", "togl_comp": "GIN + TOGL on the composition graph",
    "gin_comp": "GIN on the composition graph",
}
VARIANT = {"comp": "composition graph (100 µm grid)", "fm": "Virchow2 tile graph (112 µm)"}
GROUP = {("comp", False): "togl-minimal", ("fm", False): "togl-fm", ("comp", True): "togl-minimal-sym",
         ("fm", True): "togl-fm-sym"}
RES = {("comp", False): R1C, ("fm", False): R1F, ("comp", True): RSC, ("fm", True): RSF}


# --- helpers ------------------------------------------------------------------------------------------------------

def _N(ctx) -> Numbers:
    if "N" not in ctx:
        ctx["N"] = Numbers(ctx["root"])
    return ctx["N"]


def _tbl(head, rows, caption="", sup=False) -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    cap = f"<caption>{SUP if sup else ''}{caption}</caption>" if (caption or sup) else ""
    return f'<div class="table-box"><table>{cap}<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _pair_label(key: str) -> str:
    a, b = key.split("_minus_")
    return f"{MODEL.get(a, a)} − {MODEL.get(b, b)}"


def _ci_word(N, src) -> str:
    lo, hi = N.value(src + ".ci.0"), N.value(src + ".ci.1")
    if lo is None or hi is None:
        return parts.NOT_RECORDED
    if lo > 0:
        return "above 0"
    if hi < 0:
        return "below 0"
    return "includes 0"


def _delta(N, base, key) -> str:
    s = base + f"paired.{key}"
    return (f"{N(s + '.delta_spearman', '{:+.3f}')} (95% CI {N(s + '.ci.0', '{:+.3f}')} to "
            f"{N(s + '.ci.1', '{:+.3f}')})")


def _metrics_table(N, base, models, caption, sup=False) -> str:
    rows = []
    for m in models:
        s = base + f"metrics.{m}."
        rows.append([MODEL.get(m, m), N(s + "spearman.mean"),
                     " / ".join(N(s + f"spearman.per_repeat.{i}", "{:.3f}") for i in range(3)),
                     N(s + "auroc_stage4_vs_0.mean"), N(s + "auroc_nodular_vs_matched.mean"),
                     N(base + f"complete_runs.{m}", "{:d}")])
    return _tbl(["Model", "Spearman with stage (mean)", "per repeat", "AUROC stage 4 vs 0",
                 "AUROC nodular vs matched controls", "repeats"], rows, caption, sup)


def _paired_table(N, base, keys, caption, sup=False) -> str:
    rows = []
    for k in keys:
        s = base + f"paired.{k}"
        if N.value(s + ".delta_spearman") is None:
            rows.append([_pair_label(k), parts.missing_html(), "", ""])
            continue
        rows.append([_pair_label(k), N(s + ".delta_spearman", "{:+.3f}"),
                     f"{N(s + '.ci.0', '{:+.3f}')} to {N(s + '.ci.1', '{:+.3f}')}", _ci_word(N, s)])
    return _tbl(["Comparison", "Δ Spearman", "95% bootstrap CI", "CI"], rows, caption, sup)


def _forest(N, rows, title, caption, sup=False) -> str:
    """Inline SVG forest plot: rows = [(label, src of a paired entry)]; every printed number is tagged."""
    rows = [(lab, s) for lab, s in rows if N.value(s + ".delta_spearman") is not None]
    if not rows:
        return ""
    label_w, plot_w, right_w, row_h, top, bottom = 300, 260, 190, 24, 30, 28
    width, height = label_w + plot_w + right_w, top + row_h * len(rows) + bottom
    vals = [0.0] + [N.value(s + k) for _, s in rows for k in (".delta_spearman", ".ci.0", ".ci.1")]
    a, b = min(vals), max(vals)
    pad = (b - a) * 0.08 or 0.01
    a, b = a - pad, b + pad

    def x(v):
        return label_w + (v - a) / (b - a) * plot_w

    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{parts.esc(title)}" '
           f'xmlns="http://www.w3.org/2000/svg"><text x="0" y="14">{parts.esc(title)}</text>',
           f'<line class="zero" x1="{x(0):.1f}" y1="{top - 6}" x2="{x(0):.1f}" y2="{top + row_h * len(rows):.1f}"/>']
    for i, (lab, s) in enumerate(rows):
        y = top + row_h * i + row_h / 2
        d, lo, hi = (N.value(s + k) for k in (".delta_spearman", ".ci.0", ".ci.1"))
        xr = label_w + plot_w + 8
        out.append(
            f'<g class="row"><text x="0" y="{y + 4:.1f}">{parts.esc(lab)}</text>'
            f'<line class="ci" x1="{x(lo):.1f}" y1="{y:.1f}" x2="{x(hi):.1f}" y2="{y:.1f}"/>'
            f'<circle class="point" cx="{x(d):.1f}" cy="{y:.1f}" r="4"/>'
            f'{N.svg_text(s + ".delta_spearman", "{:+.3f}", xr, y + 4)}'
            f'<text class="val" x="{xr + 52}" y="{y + 4:.1f}">[</text>'
            f'{N.svg_text(s + ".ci.0", "{:+.3f}", xr + 60, y + 4)}'
            f'<text class="val" x="{xr + 108}" y="{y + 4:.1f}">,</text>'
            f'{N.svg_text(s + ".ci.1", "{:+.3f}", xr + 116, y + 4)}'
            f'<text class="val" x="{xr + 164}" y="{y + 4:.1f}">]</text></g>')
    for v in (a + pad, 0.0, b - pad):
        out.append(f'<text class="tick" x="{x(v):.1f}" y="{top + row_h * len(rows) + 18:.1f}" '
                   f'text-anchor="middle">{v:+.2f}</text>')  # axis ticks: positions, not results
    out.append("</svg>")
    return (f'<figure>{"".join(out)}<figcaption>{SUP if sup else ""}{caption}</figcaption></figure>')


def _domain_table(N, base, rows, caption, sup=False) -> str:
    """Median over slides and filtrations of togl_domain_metrics.py's per-slide metrics."""
    out = []
    for v, m in rows:
        f = f"variant={v}, model={m}"
        if N.value(base + f"count(variant={v}, model={m})") == 0:
            continue
        out.append([f"{VARIANT[v].split(' (')[0]}: {MODEL.get(m, m)}",
                    N(base + f"median(edge_corr; {f})", "{:.3f}"), N(base + f"median(tv; {f})", "{:.3f}"),
                    N(base + f"median(topo; {f})", "{:.3f}"), N(base + f"median(n_long; {f})", "{:g}"),
                    N(base + f"median(area_top; {f})", "{:.2f}")])
    return _tbl(["Model", "edge correlation", "TV ratio", "persistence outside top 10", "long bars",
                 "basin of top 10 bars (mm²)"], out, caption, sup)


def _stripe_table(N, base, sets, caption, sup=False) -> str:
    rows = []
    for s in sets:
        f = f"; set={s}"
        if N.value(base + f"value(n_maps{f})") is None:
            continue
        per = (f"{N(base + f'value(period_median_tiles{f})', '{:.1f}')} tiles "
               f"(IQR {N(base + f'value(period_q25_tiles{f})', '{:.1f}')}–"
               f"{N(base + f'value(period_q75_tiles{f})', '{:.0f}')}), "
               f"{N(base + f'value(period_median_um{f})', '{:.0f}')} µm") if s == "togl_regv2" else "–"
        rows.append([MODEL.get(s, s) if s != "PC1-4 raw" else "the first 4 Virchow2 PCs themselves",
                     N(base + f"value(n_slides{f})", "{:g}"), N(base + f"value(r2_col_median{f})", "{:.3f}"),
                     N(base + f"value(r2_row_median{f})", "{:.3f}"), N(base + f"value(stripe_share{f})", "{:.1%}"),
                     per])
    return _tbl(["Maps", "slides", "R² on image column (median)", "R² on image row (median)",
                 "maps with column R² > 0.5", "dominant column period"], rows, caption, sup)


def _fold_of(entry) -> int | None:
    m = re.search(r"__fold(\d+)$", entry.get("ref") or "")
    return int(m.group(1)) if m else None


def _map_pairs(ctx, folder, slide, stage, layers, sup=False, prefix="", width=MAP_W) -> str:
    root = ctx["root"]
    fj = root / folder / slide / "fields.json"
    if not fj.exists():
        return f'<p class="note">{parts.esc(folder)}/{parts.esc(slide)}: {parts.missing_html()}</p>'
    entries = {e["name"]: e for e in json.loads(fj.read_text())["fields"]}
    out = []
    for name in layers:
        if name not in entries or not (root / folder / slide / f"{name}.png").exists():
            out.append(f'<p class="note">{parts.esc(name)}: {parts.missing_html()}</p>')
            continue
        e = entries[name]
        h = parts.map_pair(root / folder / slide / f"{name}.png", e, width, slide=slide, stage=stage,
                           fold=_fold_of(e), base=ctx["base"], viewer_run=Path(folder).parent.name,
                           viewer_start=VIEWER_START.get(folder))
        out.append(h.replace("<figcaption>", f"<figcaption>{SUP if sup else ''}{prefix}", 1))
    return "".join(out)


def _panel(ctx, first_only=True):
    p = ctx["panel"]
    if first_only:
        p = p[p["order"] == 0]
    return p.sort_values(["stage", "order"])


def _maps(ctx, folder, groups, sup=False, start="") -> str:
    """Example maps: the per-experiment panel slides (one per stage), every layer group, cohort and slide scaling."""
    blocks = [f'<p class="note">Maps: <code>{parts.esc(folder)}</code>, repeat-0 fold model that held each slide out; '
              f'{MAP_W} px wide, cohort scaling (2nd–98th percentile over the slides held out by the same fold model) '
              f'and slide scaling (the slide\'s own 2nd–98th percentile). Viewer: <code>{parts.esc(start)}</code>.</p>']
    for _, r in _panel(ctx).iterrows():
        blocks.append(f'<h4>{parts.esc(r["slide"])} · stage {parts.esc(r["stage"])}</h4>')
        for title, layers in groups:
            blocks.append(f'<p class="note">{title}</p><div class="map-grid">'
                          f'{_map_pairs(ctx, folder, r["slide"], r["stage"], layers, sup)}</div>')
    return "".join(blocks)


def _layers(prefix, n=8):
    return [f"{prefix}{j}" for j in range(n)]


def _by_model(meta, group, model):
    return (meta.get("_by_model") or {}).get(group, {}).get(model)


def _runs_table(ctx, keys, caption, sup=False) -> str:
    """Compute per run group and model from report/run_metadata.json (logs, else W&B), every value tagged."""
    N, meta = _N(ctx), ctx["meta"]
    rows = []
    for g, m in keys:
        s = RM + f"_by_model.{g}.{m}"
        bm = _by_model(meta, g, m)
        if bm is None:
            rows.append([f"<code>{g}</code>", MODEL.get(m, m), parts.missing_html(), "", "", ""])
            continue
        hw = "; ".join(f"{parts.esc(h)}: {N(s + f'.hardware.{h}', '{:d}')}" for h in bm.get("hardware", {}))
        rows.append([f"<code>{g}</code>", MODEL.get(m, m), N(s + ".n_runs", "{:d}"), hw,
                     N(s + ".hours", "{:.1f}"), N(s + ".job_ids", "{}")])
    return _tbl(["W&amp;B group", "Model", "runs", "hardware (runs)", "hours", "Slurm array jobs"], rows,
                caption or "Training runs (report/run_metadata.json: training logs, else W&amp;B). Hours sum the "
                           "runs' recorded wall-clock seconds; export retraining is not counted.", sup)


def _code_note(ctx) -> str:
    commit = ctx["stamp"].get("commit") or parts.NOT_RECORDED
    return (f"{commit} (the commit this report was built from; the code as it was at run time was not recorded, "
            "there is no rerun to verify equivalence)")


TRAIN_SETTINGS = ["HIDDEN", "K", "LR", "WEIGHT_DECAY", "EPOCHS", "BATCH", "REPEATS", "FOLDS", "SEED", "N_BOOT"]


def _settings(ctx, env: dict, extra=()) -> dict:
    vals = config_values(ctx["root"] / "togl_config.py")
    out = {**env}
    for k in TRAIN_SETTINGS + list(extra):
        out[f"togl_config.{k}"] = vals.get(k)
    return out


def _repro(ctx, env, models, commands, outputs, wandb_group, extra=()) -> str:
    root = ctx["root"]
    return parts.reproduce_block({
        "commit": _code_note(ctx),
        "settings": {**_settings(ctx, env, extra), "models": ", ".join(models)},
        "commands": ["Order reconstructed from the inputs each step reads; the run order itself was not recorded.",
                     "cd gtex-liver-topo-gnn   (every sbatch file cd's there itself)", *commands],
        "seeds": f"togl_config.SEED = {config_values(root / 'togl_config.py').get('SEED')}; each run seeds "
                 "SEED + 1000·repeat + fold (togl_train.py); bootstrap with SEED",
        "splits_sha256": f"out/togl/splits.csv: {parts.file_sha256(root / 'out/togl/splits.csv') or parts.NOT_RECORDED}"
                         " (3 repeats × 5 folds, stratified by stage; the same for every model and graph)",
        "label_sha256": [f"phase1_ordinal.csv: {parts.file_sha256(root / 'phase1_ordinal.csv') or parts.NOT_RECORDED}",
                         f"phase1_groups.csv: {parts.file_sha256(root / 'phase1_groups.csv') or parts.NOT_RECORDED}"],
        "job_ids": "in the training-run table below",
        "hardware": "in the training-run table below (#SBATCH lines of the sbatch files above for the rest)",
        "hours": "in the training-run table below",
        "wandb_group": wandb_group,
        "outputs": outputs,
    })


def _status(criterion: str) -> str:
    return (f'<p><span class="chip na">{STATUS}</span></p>'
            f'<p><strong>Decision criterion.</strong> {criterion}</p>')


GRAPH_OF = {R1C: "composition graph", RSC: "composition graph", R1F: "Virchow2 graph", RSF: "Virchow2 graph"}


def _ci_phrase(w: str) -> str:
    return "includes 0" if w == "includes 0" else ("lies " + w if w in ("above 0", "below 0") else w)


def _parts_list(N, base, keys) -> list[str]:
    """One generated sentence per comparison, prefixed with its graph: Δ with CI and where the CI lies."""
    out = []
    g = GRAPH_OF.get(base, base.split("#")[0])
    for k in keys:
        s = base + f"paired.{k}"
        if N.value(s + ".delta_spearman") is None:
            out.append(f'<span class="graph">{g}:</span> {_pair_label(k)}: {parts.missing_html()}.')
            continue
        out.append(f'<span class="graph">{g}:</span> {_pair_label(k)}: {_delta(N, base, k)}; the CI '
                   f"{_ci_phrase(_ci_word(N, s))}.")
    return out


def _count_ci(N, items) -> dict:
    """{'above 0': n, 'below 0': n, 'includes 0': n} over the (base, key) items."""
    c = {"above 0": 0, "below 0": 0, "includes 0": 0}
    for base, k in items:
        w = _ci_word(N, base + f"paired.{k}")
        if w in c:
            c[w] += 1
    return c


def _no_gain(N, items, a: str, b: str) -> str:
    """A generated sentence on whether model a beat b over the (base, key) items: where the CIs lie."""
    c = _count_ci(N, items)
    n = sum(c.values())
    if n == 0:
        return f"{a} vs {b}: {parts.NOT_RECORDED}."
    if c["above 0"] == 0:
        tail = f" (below 0 in {c['below 0']})" if c["below 0"] else ""
        return f"{a} did not beat {b}: no CI of the {n} comparisons lies above 0{tail}."
    return (f"{a} vs {b}: the CI lies above 0 in {c['above 0']} of {n} comparisons, includes 0 in "
            f"{c['includes 0']} and lies below 0 in {c['below 0']}; with this many comparisons, a single CI off 0 is "
            "weak evidence.")


def _direction(N, a_src, b_src) -> str:
    a, b = N.value(a_src), N.value(b_src)
    if a is None or b is None:
        return "changed (not recorded)"
    return "fell" if b < a else "rose" if b > a else "stayed"


# --- 0. verdict ---------------------------------------------------------------------------------------------------

# Section 0 rows: (key in results.json "paired", label, kind). kind: "control" = a topological model against its
# matched control; "gin" / "ridge" = against a baseline; "h1" = H0+H1 against H0; "ref" = a control against GIN
# (reference rows, not counted). A key togl_eval.py never computed renders as "not computed" (no eval rerun).
VERDICT_ROWS = [
    ("togl_minus_control", "TOGL − capacity control", "control"),
    ("togl_minus_gin", "TOGL − GIN", "gin"),
    ("togl_minus_ridge_composition_phase1", "TOGL − ridge (composition)", "ridge"),
    ("togl_regweak_minus_control_regweak", "TOGL reg. v1 weak − its control", "notrained"),
    ("togl_regweak_minus_gin", "TOGL reg. v1 weak − GIN", "gin"),
    ("togl_regweak_minus_ridge_composition_phase1", "TOGL reg. v1 weak − ridge (composition)", "ridge"),
    ("togl_regstrong_minus_control_regstrong", "TOGL reg. v1 strong − its control", "control"),
    ("togl_regstrong_minus_gin", "TOGL reg. v1 strong − GIN", "gin"),
    ("togl_regstrong_minus_ridge_composition_phase1", "TOGL reg. v1 strong − ridge (composition)", "ridge"),
    ("togl_regv2_minus_control_regv2", "TOGL reg. v2 − its control", "control"),
    ("togl_regv2_minus_gin", "TOGL reg. v2 − GIN", "gin"),
    ("togl_regv2_minus_ridge_composition_phase1", "TOGL reg. v2 − ridge (composition)", "ridge"),
    ("gfl_minus_gfl_values", "GFL H0 − values control", "control"),
    ("gfl_minus_gin", "GFL H0 − GIN", "gin"),
    ("gfl_minus_ridge_composition_phase1", "GFL H0 − ridge (composition)", "ridge"),
    ("gfl_h01_minus_gfl_values", "GFL H0+H1 − values control", "control"),
    ("gfl_h01_minus_gin", "GFL H0+H1 − GIN", "gin"),
    ("gfl_h01_minus_ridge_composition_phase1", "GFL H0+H1 − ridge (composition)", "ridge"),
    ("gfl_h01_minus_gfl", "GFL H0+H1 − GFL H0", "h1"),
    ("gfl_h1_minus_gfl_values", "GFL H1 − values control", "control"),
    ("gfl_h1_minus_gin", "GFL H1 − GIN", "gin"),
    ("gfl_h1_minus_ridge_composition_phase1", "GFL H1 − ridge (composition)", "ridge"),
    ("control_minus_gin", "reference: capacity control − GIN", "ref"),
    ("gfl_values_minus_gin", "reference: GFL values control − GIN", "ref"),
    ("gin_minus_ridge_composition_phase1", "reference: GIN − ridge (composition)", "ref"),
]
VERDICT_FM_ROWS = [
    ("togl_minus_ridge_fm_mean", "TOGL − ridge (Virchow2 mean)", "ridge"),
    ("togl_regweak_minus_ridge_fm_mean", "TOGL reg. v1 weak − ridge (Virchow2 mean)", "ridge"),
    ("togl_regstrong_minus_ridge_fm_mean", "TOGL reg. v1 strong − ridge (Virchow2 mean)", "ridge"),
    ("togl_regv2_minus_ridge_fm_mean", "TOGL reg. v2 − ridge (Virchow2 mean)", "ridge"),
    ("gfl_minus_ridge_fm_mean", "GFL H0 − ridge (Virchow2 mean)", "ridge"),
    ("gfl_h01_minus_ridge_fm_mean", "GFL H0+H1 − ridge (Virchow2 mean)", "ridge"),
    ("gfl_h1_minus_ridge_fm_mean", "GFL H1 − ridge (Virchow2 mean)", "ridge"),
    ("gin_minus_ridge_fm_mean", "reference: GIN − ridge (Virchow2 mean)", "ref"),
]
NOT_COMPUTED = ('<span class="missing not-computed">not computed</span> (no such pair in '
                '<code>togl_eval.py</code>)')
# For a model's gain over GIN: the control whose own gain over GIN puts it in context.
GIN_CONTEXT = {"togl": "control_minus_gin", "togl_regweak": "control_minus_gin", "togl_regstrong": "control_minus_gin",
               "togl_regv2": "control_minus_gin", "gfl": "gfl_values_minus_gin", "gfl_h01": "gfl_values_minus_gin",
               "gfl_h1": "gfl_values_minus_gin"}
CONTROL_OF = {"togl": "togl_minus_control", "togl_regstrong": "togl_regstrong_minus_control_regstrong",
              "togl_regv2": "togl_regv2_minus_control_regv2", "gfl": "gfl_minus_gfl_values",
              "gfl_h01": "gfl_h01_minus_gfl_values", "gfl_h1": "gfl_h1_minus_gfl_values"}


def _gin_ref(N, b, m):
    """The control to set a model's gain over GIN against: its own matched control when that control was compared
    with GIN in this results file, else the GIN_CONTEXT fallback. Returns (key or None, is_own_matched_control)."""
    ck = CONTROL_OF.get(m)
    own = ck.split("_minus_", 1)[1] + "_minus_gin" if ck else None
    if own and N.value(b + f"paired.{own}.delta_spearman") is not None:
        return own, True
    ref = GIN_CONTEXT.get(m)
    return ref, (ref is not None and ref == own)


def _gin_context(N, above) -> str:
    """Generated: are all CIs above 0 against GIN, and does a control without topology beat GIN by as much or more?
    The control is called "matched" only when it is the model's own matched control; otherwise (TOGL + regulariser
    v1/v2, whose own controls were never compared with GIN) the text says which control stands in."""
    if not above:
        return "No comparison in the tables has a CI above 0."
    non_gin = [(b, k) for b, k in above if not k.endswith("_minus_gin")]
    lines = []
    as_much = 0
    stand_ins = []  # labels of models compared via a control that is not their own matched control
    for b, k in above:
        if not k.endswith("_minus_gin"):
            continue
        m = k[: -len("_minus_gin")]
        ref, own = _gin_ref(N, b, m)
        d = N.value(b + f"paired.{k}.delta_spearman")
        rd = N.value(b + f"paired.{ref}.delta_spearman") if ref else None
        g = GRAPH_OF[b]
        line = f"{g}, {_pair_label(k)} {N(b + f'paired.{k}.delta_spearman', '{:+.3f}')}"
        if rd is None:
            lines.append(line + f"; the control against GIN is {parts.NOT_RECORDED}")
            continue
        more = rd >= d
        as_much += more
        ck = CONTROL_OF.get(m)
        role = "matched control" if own else "unregularised capacity control"
        line += (f"; {role}: {_pair_label(ref)} {N(b + f'paired.{ref}.delta_spearman', '{:+.3f}')} "
                 f"({'as much or more' if more else 'less'})")
        if not own:
            stand_ins.append(MODEL.get(m, m))
            if ck:
                own_ctl = ck.split("_minus_", 1)[1]
                line += f" (its own control, {MODEL.get(own_ctl, own_ctl)}, was not compared with GIN)"
            else:
                line += " (it has no matched control)"
        if not more and ck and N.value(b + f"paired.{ck}.delta_spearman") is not None:
            line += (f", but {_pair_label(ck)} is {N(b + f'paired.{ck}.delta_spearman', '{:+.3f}')} with a CI that "
                     f"{_ci_phrase(_ci_word(N, b + f'paired.{ck}'))}")
        lines.append(line)
    n_gin = len(above) - len(non_gin)
    head = (f"Every CI above 0 ({len(above)}) is against GIN." if not non_gin else
            f"{n_gin} of the {len(above)} CIs above 0 are against GIN; the others: "
            + ", ".join(f"{GRAPH_OF[b]}, {_pair_label(k)}" for b, k in non_gin) + ".")
    which = ("the matched control without topology" if not stand_ins else
             "a control without topology (the model's matched control; for "
             + ", ".join(dict.fromkeys(stand_ins)) + " the unregularised capacity control, because they have "
             "no own control compared with GIN)")
    tail = (f" In each case {which} beats GIN by as much or more, so the gain over GIN comes from the added layer "
            "or readout, not from persistence." if n_gin and as_much == n_gin else
            f" In {as_much} of these {n_gin} cases {which} beats GIN by as much or more.")
    return head + tail + " " + "; ".join(lines) + "."


def verdict(ctx) -> str:
    N = _N(ctx)
    tables, charts = [], []
    items = []  # (base, key, kind) of the computed, counted rows
    for v, base in (("comp", RSC), ("fm", RSF)):
        rows_def = VERDICT_ROWS + (VERDICT_FM_ROWS if v == "fm" else [])
        rows = []
        for k, lab, kind in rows_def:
            s = base + f"paired.{k}"
            lab_html = f"<em>{lab}</em>" if kind == "ref" else lab
            if kind == "notrained":
                rows.append([lab_html, '<span class="missing not-computed">no matched control</span> (only the strong '
                             'v1 strength has a control model, <code>control_regstrong</code>)', "", ""])
                continue
            if N.value(s + ".delta_spearman") is None:
                rows.append([lab_html, NOT_COMPUTED, "", ""])
                continue
            if kind != "ref":
                items.append((base, k, kind))
            rows.append([lab_html, N(s + ".delta_spearman", "{:+.3f}"),
                         f"{N(s + '.ci.0', '{:+.3f}')} to {N(s + '.ci.1', '{:+.3f}')}", _ci_word(N, s)])
        tables.append(_tbl(["Comparison", "Δ Spearman", "95% CI", "CI"], rows,
                           f"{VARIANT[v]}, symmetrised edges ({base.split('#')[0]}): paired difference in the "
                           "out-of-fold Spearman correlation with stage, mean over 3 repeats; bootstrap over slides. "
                           "Rows in italics are reference rows (a control or GIN against a baseline) and are not "
                           "counted below."))
        charts.append(_forest(N, [(lab, base + f"paired.{k}") for k, lab, _ in rows_def],
                              f"Δ Spearman, {VARIANT[v]}",
                              f"Forest plot of the computed rows of the table above ({base.split('#')[0]}); line = "
                              "95% bootstrap CI."))
    pairs = [(b, k) for b, k, _ in items]
    c = _count_ci(N, pairs)
    ct = _count_ci(N, [(b, k) for b, k, kind in items if kind == "control"])
    cr = _count_ci(N, [(b, k) for b, k, kind in items if kind == "ridge"])
    above = [(b, k) for b, k in pairs if _ci_word(N, b + f"paired.{k}") == "above 0"]
    gin_ctx = _gin_context(N, above)
    n_nc = sum(1 for v in ("comp", "fm") for k, _, kind in VERDICT_ROWS + (VERDICT_FM_ROWS if v == "fm" else [])
               if kind not in ("ref", "notrained") and N.value(RES[(v, True)] + f"paired.{k}.delta_spearman") is None)
    if ct["above 0"] == 0 and cr["above 0"] == 0:
        meaning = ("On this cohort and this label, learned filtrations, fed back into the network (TOGL) or used as the "
                   "only input to the prediction (GFL), did not beat their matched controls without topology or "
                   "connectivity in any comparison, nor the ridge baselines. This is consistent with Phase 1 and 1b, "
                   "and with composition carrying the stage signal these models find: a ridge regression on slide "
                   f"composition reaches the same band (Spearman {N(RSC + 'metrics.ridge_composition_phase1.spearman.mean')}); "
                   "Phase 2 ran no ablation that shows it directly.")
    else:
        meaning = (f"{ct['above 0']} of the {sum(ct.values())} comparisons with a matched control and "
                   f"{cr['above 0']} of the {sum(cr.values())} comparisons with a ridge baseline have a CI above 0; "
                   "without a consistent pattern across graphs and models and with this many uncorrected comparisons, "
                   "this is weak evidence for a gain from learned topology.")
    # precision: the widest and narrowest matched-control CI, stage-0 share, AUROC ceiling
    ctl = [(b, k) for b, k, kind in items if kind == "control"]
    if ctl:
        hi_b, hi_k = max(ctl, key=lambda bk: N.value(bk[0] + f"paired.{bk[1]}.ci.1"))
        prec = (f"The comparisons are imprecise: the matched-control CIs reach up to "
                f"{N(hi_b + f'paired.{hi_k}.ci.1', '{:+.3f}')} ({GRAPH_OF[hi_b]}, {_pair_label(hi_k)}, CI from "
                f"{N(hi_b + f'paired.{hi_k}.ci.0', '{:+.3f}')}), so gains of a few hundredths of Spearman are not "
                "excluded. ")
    else:
        prec = ""
    au = [(b, m) for b in (RSC, RSF) for m in (N.value(b + "metrics") or {})]
    au_lo = min(au, key=lambda bm: N.value(bm[0] + f"metrics.{bm[1]}.auroc_stage4_vs_0.mean"))
    au_hi = max(au, key=lambda bm: N.value(bm[0] + f"metrics.{bm[1]}.auroc_stage4_vs_0.mean"))
    prec += (f"Stage 0 dominates the cohort ({N(SCORES + 'count(variant=comp, run=sym, model=gin, stage=0.0)', '{:d}')} "
             f"of {N(SCORES + 'count(variant=comp, run=sym, model=gin)', '{:d}')} slides), and the stage 4 vs 0 AUROC "
             f"of every model lies between {N(au_lo[0] + f'metrics.{au_lo[1]}.auroc_stage4_vs_0.mean')} and "
             f"{N(au_hi[0] + f'metrics.{au_hi[1]}.auroc_stage4_vs_0.mean')}, at the ceiling, so it cannot tell the "
             "models apart; the Spearman correlation carries the comparison.")
    best = []
    for v, base in (("comp", RSC), ("fm", RSF)):
        ms = (N.value(base + "metrics") or {}).keys()
        sp = {m: N.value(base + f"metrics.{m}.spearman.mean") for m in ms}
        lo_m, hi_m = min(sp, key=sp.get), max(sp, key=sp.get)
        best.append(f"{VARIANT[v]}: from {N(base + f'metrics.{lo_m}.spearman.mean')} ({MODEL.get(lo_m, lo_m)}) to "
                    f"{N(base + f'metrics.{hi_m}.spearman.mean')} ({MODEL.get(hi_m, hi_m)})")
    return f"""
<div class="verdict"><strong>Phase 2: {STATUS}</strong></div>
<p><strong>What was tested.</strong> Whether a filtration learned by a graph neural network (TOGL, then a
slide-level readout of learned persistence diagrams, GFL) predicts the ordinal fibrosis stage better than the same
network without persistence, on two graphs per slide: a 100 µm grid with cell-type composition, and a 112 µm tile
graph with Virchow2 embeddings. All of Phase 2 ran after Phase 1 was NO-GO and is exploratory (section 1).</p>
<p><strong>What came out.</strong> Across the {sum(c.values())} computed paired comparisons of a topological
model in the tables below (current, symmetrised runs; {n_nc} more rows were not computed by <code>togl_eval.py</code>
and are marked so; reference rows not counted), the 95% CI includes 0 in {c['includes 0']}, lies above 0 in {c['above 0']} and below 0 in
{c['below 0']}. For the {sum(ct.values())} comparisons of a topological model with its matched control (TOGL vs the
capacity control, each regularised TOGL vs its control, each GFL model vs the values-only control), the CI includes 0
in {ct['includes 0']}, lies above 0 in {ct['above 0']} and below 0 in {ct['below 0']}. These are many comparisons
without correction, so single CIs off 0 are expected by chance. Mean Spearman correlations with stage lie in a narrow
band: {'; '.join(best)}; a linear model on slide composition reaches
{N(RSC + 'metrics.ridge_composition_phase1.spearman.mean')}.</p>
<p><strong>Against GIN.</strong> {gin_ctx}</p>
<p><strong>Precision.</strong> {prec}</p>
<p><strong>What it means for the persistent-homology question.</strong> {meaning} It does not test the prompt's
primary design (section 1), and the maps (sections 4 and 5) are the evidence for what the filtrations look at.</p>
<h3>Summary: current (symmetrised) runs</h3>
{tables[0]}
{charts[0]}
{tables[1]}
{charts[1]}
"""


# --- 1. status and question ---------------------------------------------------------------------------------------

def status(ctx) -> str:
    N = _N(ctx)
    return f"""
<p><strong>Status: all of Phase 2 is exploratory.</strong> The prompt (5) runs Phase 2 only after Phase 1 passes;
Phase 1 was {N.chip(P1 + 'go', 'GO', 'NO-GO')} (see the Phase 1 report). Phase 2 was run afterwards at Simon's request
("Do a minimal TOGL benchmark overnight ... Reasonable setup. You're the boss.", quoted in
<code>togl_config.py</code>). The config comments and module docstrings record the later experiments as Simon's
requests, except regulariser v2, which is recorded only as the response to v1 being gamed.</p>
<p><strong>Not run:</strong> the prompt's pre-registered primary comparison (5.2: GIN with and without one TOGL layer on
the cell-level Delaunay graph with the topocyte cell features) was not run; every model here runs on a coarse grid or
tile graph. The prompt's stability analysis (5.2: correlation of the learned maps across seeds and folds) was not done,
so the maps below are shown from one fold model per slide and their stability is unknown. Also not done: nested
tuning, GCN and GAT backbones, control (c) (a filtration initialised to the stromal share), runtime and memory
profiling beyond the training logs.</p>
<p><strong>Question.</strong> As in the prompt (5.2): does a learned filtration find more than the fixed stromal-fraction
filtration of Phase 1? Primary task: ordinal fibrosis stage; secondary: nodular cirrhosis against matched controls.</p>
<p><strong>Decision criteria.</strong> Only two are recorded in a file before the run they govern (the "hypothesis"
of each experiment section is the report's phrasing of the recorded request, not a pre-registration):</p>
{_ul([
    "4.1 (and the unchanged 4.2): <code>togl_config.py</code>, written before training: \"Primary comparison, fixed now: "
    "... the out-of-fold Spearman correlation of TOGL vs GIN and of TOGL vs the capacity control, as paired differences "
    "with bootstrap CIs over slides, averaged over repeats.\" It fixes the comparison, not a threshold for success.",
    "4.6 and 4.7: <code>gfl_model.py</code> names <code>gfl_values</code> \"the key control\" of the GFL readout.",
    "4.3, 4.4, 4.5: the settings were fixed before training (config comments), but no criterion for success was "
    "recorded. The reading of each experiment is therefore descriptive.",
])}
"""


# --- 2. data ------------------------------------------------------------------------------------------------------

def data(ctx) -> str:
    N = _N(ctx)
    sc = SCORES + "count(variant=comp, run=oneway, model=gin"
    return f"""
<p>Cohort, labels, review and splits as in the Phase 1 report (<code>report_phase1.html</code>, section 2). The
benchmark uses the ordinal series of <code>phase1_ordinal.csv</code> without the development set:
{N(sc + ')', '{:d}')} slides, stage 0: {N(sc + ', stage=0.0)', '{:d}')}, stage 1: {N(sc + ', stage=1.0)', '{:d}')},
stage 2: {N(sc + ', stage=2.0)', '{:d}')}, stage 4: {N(sc + ', stage=4.0)', '{:d}')} (counted in
<code>out/scores.csv</code>). The secondary AUROC uses the {N(GROUPS + 'count(group=nodular)', '{:d}')} nodular slides
and their {N(GROUPS + 'count(group=control)', '{:d}')} matched controls of <code>phase1_groups.csv</code>. Every model,
graph and experiment uses the same splits, <code>out/togl/splits.csv</code>: {N(CFG + 'REPEATS', '{:d}')} repeats ×
{N(CFG + 'FOLDS', '{:d}')} folds, stratified by stage.</p>
<h3>Two graphs per slide</h3>
{_ul([
    f"<strong>Composition graph</strong> (<code>togl_graphs.py</code>): one node per 100 µm bin of tissue, 4-neighbour "
    f"edges (planar), median {N(DMS + 'median(n_nodes; variant=comp, model=togl, filtration=1)', '{:.0f}')} nodes per "
    "slide. 15 node features: the smoothed share of each of the 14 HistoPLUS cell types (Gaussian σ 100 µm) and "
    "log(1 + smoothed cells per mm²).",
    f"<strong>Virchow2 tile graph</strong> (<code>togl_fm_graphs.py</code>): the 112 µm tiles (226 px) of the histopath "
    f"pipeline, 4-neighbour edges within each tissue piece, median "
    f"{N(DMS + 'median(n_nodes; variant=fm, model=togl, filtration=1)', '{:.0f}')} nodes per slide. Node features: the "
    f"Virchow2 tile embedding (2560-d) reduced to {N('togl_fm_graphs.py#N_PCS', '{:d}')} principal components, which "
    f"explain {N(PCA + 'explained.sum', '{:.1%}')} of the variance of the "
    f"{N(PCA + 'n_fit', '{:,d}')} tiles they were fitted on.",
])}
<p><strong>Why Virchow2.</strong> Simon asked what TOGL would highlight on foundation-model embeddings
(<code>togl_fm_graphs.py</code>). The docstring records the choice: Virchow2 is \"the only large pathology foundation
model precomputed for all 502 slides\"; the report design notes that UNI was absent for all slides.</p>
<p><strong>PCA: label-free but transductive.</strong> The PCA was fitted once, without labels, on
{N('togl_fm_graphs.py#N_SAMPLE', '{:d}')} random tiles per slide of all benchmark slides, held-out slides included;
the feature standardisation is refitted on the training folds (<code>togl_train.py</code>). The held-out slides thus
shaped the 64 axes, though not through their stage (section 6).</p>
"""


# --- 3. shared methods --------------------------------------------------------------------------------------------

def methods(ctx) -> str:
    N = _N(ctx)
    return f"""
<h3>Models (<code>togl_model.py</code>, <code>gfl_model.py</code>)</h3>
{_ul([
    f"<strong>GIN</strong>: 3 GIN layers with {N(CFG + 'HIDDEN', '{:d}')} hidden units, mean and max pooling, a linear "
    "head for the stage.",
    f"<strong>GIN + TOGL</strong> (Horn et al., ICLR 2022, reimplemented in current PyTorch Geometric): one TOGL layer "
    f"after the first GIN layer. An MLP maps each node embedding to k = {N(CFG + 'K', '{:d}')} vertex filtrations; "
    "dimension-0 persistence of each gives every node a (birth, death) pair, gathered from the filtration values so "
    "gradients flow; an MLP embeds (f, death − f) and adds it to the node embedding. Dimension 1 is left out (on a "
    "bare graph its classes never die).",
    "<strong>Capacity control</strong>: the same layer and parameters with death := f, i.e. zero persistence everywhere.",
    "<strong>GFL</strong> (after Graph Filtration Learning, Hofer et al., ICML 2020): GIN layers, then an MLP to k "
    f"filtrations in (0, 1); the dimension-0 persistence diagram of each is vectorised by "
    f"{N('gfl_model.py#M', '{:d}')} learnable rational-hat structure elements on the finite bars and "
    f"{N('gfl_model.py#M_ESS', '{:d}')} on the essential births, summed per 100 nodes; an MLP on these vectors and "
    "log(number of nodes) predicts the stage. There is no node pooling: the prediction passes through the diagrams.",
    "<strong>GFL values control</strong> (<code>gfl_values</code>, \"the key control\" in <code>gfl_model.py</code>): "
    "every vertex gives the degenerate bar (f(v), f(v)), so the readout sees the distribution of filtration values "
    "without connectivity; same parameters.",
    "<strong>GFL with H1</strong> (<code>gfl_h01</code>: H0 plus dimension-1 bars with their own structure elements; "
    "<code>gfl_h1</code>: dimension-1 bars only). A dimension-1 bar is an 8-connected region of high f enclosed by a "
    "ring of lower f (e.g. parenchyma enclosed by septa, if the model learns low f on septa); loops around tissue gaps "
    "never die and are ignored.",
    f"<strong>Domain regularisers</strong> (4.3, 4.4): penalties on total variation and on the share of persistence "
    f"outside the {N('togl_model.py#TOP_M', '{:d}')} longest bars; definitions in the experiment sections.",
    "<strong>Baselines</strong>: ridge regression on the 14 slide-level cell-type shares plus the Phase 1 primary "
    "statistic; for the Virchow2 graph also ridge on the slide-mean of the 64 PCs (a linear probe). Same splits.",
])}
<h3>Persistence (<code>togl_persistence.py</code>)</h3>
<p>Lower-star filtration on the graph: a vertex enters at f(v), an edge at the larger endpoint value; union-find with
the elder rule in Numba on CPU, returning death vertex indices so births and deaths are gathered from f on the device.
Dimension 1 (GFL with H1) is computed by duality: superlevel H0 on the 8-neighbour graph of the lattice, with the
lattice border and gaps as "outside". Tests: <code>test_togl_persistence.py</code> compares the finite H0 pairs with
GUDHI on random grids; <code>test_h1.py</code> compares H1 by duality with GUDHI's cubical complex (full rectangles,
masks with gaps and pieces, a ring around a peak, a hole around a gap ignored); <code>test_gfl_model.py</code> and
<code>test_togl_model.py</code> check that gradients reach the filtrations and that each control has the same
parameters as its model.</p>
<h3>Training and evaluation (<code>togl_train.py</code>, <code>togl_eval.py</code>)</h3>
{_ul([
    f"Weighted mean squared error on the stage (each stage the same total weight), Adam, learning rate "
    f"{N(CFG + 'LR', '{:g}')}, weight decay {N(CFG + 'WEIGHT_DECAY', '{:g}')}, batch {N(CFG + 'BATCH', '{:d}')}, "
    f"{N(CFG + 'EPOCHS', '{:d}')} epochs, fixed hyperparameters, no early stopping and no nested tuning (the held-out "
    "fold selects nothing).",
    f"{N(CFG + 'REPEATS', '{:d}')} repeats × {N(CFG + 'FOLDS', '{:d}')} folds; each slide is predicted by the fold model "
    "that held it out; seed SEED + 1000·repeat + fold.",
    "Metrics per repeat, then averaged: Spearman correlation of out-of-fold predictions with stage; AUROC stage 4 vs "
    "stage 0; AUROC of the nodular slides vs their matched controls.",
    f"Paired comparisons: the difference in Spearman between two models, averaged over repeats, with a 95% bootstrap CI "
    f"from {N(CFG + 'N_BOOT', '{:d}')} resamples of slides (the same draw for both models and all repeats).",
    "Maps: for every slide, the repeat-0 model of the fold that held it out is retrained with the same seed and its "
    "filtrations exported (<code>export*</code> modes of <code>togl_train.py</code>); the viewer layers are rendered "
    "from those exports (<code>togl_render.py</code>, <code>togl_fm_render.py</code>).",
    "Domain metrics (<code>togl_domain_metrics.py</code>), per slide and filtration, from the same exports: edge "
    "correlation of f (1 = smooth); total-variation ratio as in regulariser v1; share of finite persistence outside "
    "the 10 longest bars; number of bars longer than 10% of the filtration's range; mean basin area of the 10 longest "
    "bars. The tables show medians over slides and filtrations.",
])}
"""


# --- 4.x experiments ----------------------------------------------------------------------------------------------

FM_ONE_WAY_START = "bash start_togl_fm_viewer.sh togl_fm"
SYM_START = "bash start_togl_fm_viewer.sh"
COMP_ONE_WAY_START = "bash start_togl_viewer.sh"
# The viewer each map folder's links need (a viewer started on another run shows its own layer of the same name).
VIEWER_START = {V1C: COMP_ONE_WAY_START, V1F: FM_ONE_WAY_START, VS: SYM_START}


def exp_4_1(ctx) -> str:
    N = _N(ctx)
    keys = ["togl_minus_gin", "togl_minus_control", "control_minus_gin", "togl_minus_ridge_composition_phase1",
            "gin_minus_ridge_composition_phase1"]
    return f"""
{_status("Fixed before training in <code>togl_config.py</code>: TOGL vs GIN and TOGL vs the capacity control, paired "
         "Spearman differences with bootstrap CIs (secondary: AUROC nodular vs matched; baseline: ridge). No threshold "
         "for success was recorded.")}
<p><strong>Why.</strong> After Phase 1 failed, Simon asked for a minimal TOGL benchmark overnight. Hypothesis: a
learned dimension-0 filtration on the composition grid lets GIN predict stage better than the same layer without
persistence.</p>
<p><strong>What changed.</strong> The first learned-filtration run; settings in sections 2 and 3, models GIN, GIN +
TOGL and the capacity control, plus the ridge baseline.</p>
<h3>Results</h3>
{_metrics_table(N, R1C, ["gin", "togl", "control", "ridge_composition_phase1"],
                "Out-of-fold metrics, composition graph, one-way edges (out/togl/results.json).", sup=True)}
{_paired_table(N, R1C, keys, "Paired Spearman differences (out/togl/results.json).", sup=True)}
{_forest(N, [(_pair_label(k), R1C + f"paired.{k}") for k in keys], "Δ Spearman, composition, one-way edges",
         "Forest plot of the paired differences (out/togl/results.json).", sup=True)}
<h3>Domain metrics</h3>
{_domain_table(N, DM1, [("comp", "togl")], "Computed later, with 4.3 (out/togl_domain_metrics.csv).", sup=True)}
<h3>Example maps: the 8 learned filtrations</h3>
{_maps(ctx, V1C, [("TOGL filtrations 1–8 (<code>filt_*</code>)", _layers("filt_"))], sup=True,
       start=COMP_ONE_WAY_START)}
<h3>Reading</h3>
{_ul(_parts_list(N, R1C, keys) + [
    _no_gain(N, [(R1C, "togl_minus_control"), (R1C, "togl_minus_gin")], "TOGL", "GIN and the capacity control"),
    _no_gain(N, [(R1C, "togl_minus_ridge_composition_phase1"), (R1C, "gin_minus_ridge_composition_phase1")],
             "The networks", "the ridge baseline on composition"),
    "These numbers are superseded by 4.5: the graphs had one-way edges."])}
<h3>Known flaws</h3>
{_ul(["One-way edges: GIN message passing saw only the left and upper neighbours (found in 4.5).",
      "Coarse grid graph instead of the prompt's cell graph; fixed hyperparameters; no stability analysis.",
      "<code>togl_report.md</code>, written after this run, says \"CPU only ... 0 GPU-hours\"; that is true of this "
      "run only (training-run table below); later runs used GPUs."])}
<h3>Reproduce</h3>
{_repro(ctx, {"TOGL_VARIANT": "comp", "TOGL_SYM": "0 (one-way edges)", "mode": "run (INDEX over MODELS)"},
        ["gin", "togl", "control"],
        ["sbatch togl_graphs.sbatch     # array 0-29: togl_graphs.py TASK 30 -> out/togl/graphs",
         ".venv/bin/python togl_train.py splits   # -> out/togl/splits.csv",
         "sbatch togl_train.sbatch      # array 0-44, CPU (shortq): togl_train.py run INDEX; INDEX = 15·model + 5·repeat + fold over (gin, togl, control)",
         "sbatch togl_eval.sbatch       # togl_eval.py -> out/togl/results.json (later evals add the 4.3/4.4 models)",
         "sbatch togl_export.sbatch     # array 0-4: retrain togl repeat 0, fold k; export -> out/togl/filtrations",
         "sbatch togl_render_values.sbatch   # viewer layers -> out/togl/viewer (and the FM viewers)"],
        ["out/togl/results.json", "out/togl/preds/", "out/togl/filtrations/", "out/togl/models/", "out/togl/viewer/"],
        "togl-minimal")}
{_runs_table(ctx, [("togl-minimal", m) for m in ("gin", "togl", "control")], "", sup=True)}
"""


def exp_4_2(ctx) -> str:
    N = _N(ctx)
    keys = ["togl_minus_gin", "togl_minus_control", "control_minus_gin", "togl_minus_ridge_fm_mean",
            "gin_minus_ridge_fm_mean", "togl_minus_ridge_composition_phase1", "togl_minus_togl_comp",
            "gin_minus_gin_comp"]
    return f"""
{_status("None beyond 4.1's: <code>togl_config.py</code> adds the Virchow2 variant with \"everything else, including "
         "the splits, models and hyperparameters, unchanged\", so the 4.1 comparisons apply; no threshold was recorded.")}
<p><strong>Why.</strong> Simon: \"I'd be interested what TOGL would highlight if trained on foundation model
embeddings\" (<code>togl_fm_graphs.py</code>). Hypothesis: on richer node features than composition, a learned
filtration finds structure that composition misses.</p>
<p><strong>What changed.</strong> The graph (112 µm Virchow2 tile graph, 64 PCs; section 2) and the hardware (one L4
GPU); models, splits and settings as in 4.1. A second baseline, ridge on the slide-mean PCs.</p>
<h3>Results</h3>
{_metrics_table(N, R1F, ["gin", "togl", "control", "ridge_fm_mean", "ridge_composition_phase1"],
                "Out-of-fold metrics, Virchow2 graph, one-way edges (out/togl_fm/results.json).", sup=True)}
{_paired_table(N, R1F, keys, "Paired Spearman differences (out/togl_fm/results.json); \"on the composition graph\" "
               "compares with the 4.1 run of the same model.", sup=True)}
{_forest(N, [(_pair_label(k), R1F + f"paired.{k}") for k in keys], "Δ Spearman, Virchow2, one-way edges",
         "Forest plot of the paired differences (out/togl_fm/results.json).", sup=True)}
<h3>Domain metrics</h3>
{_domain_table(N, DM1, [("fm", "togl")], "Computed later, with 4.3 (out/togl_domain_metrics.csv).", sup=True)}
<h3>Example maps: the 8 learned filtrations</h3>
{_maps(ctx, V1F, [("Virchow2 TOGL filtrations 1–8 (<code>fm_filt_*</code>)", _layers("fm_filt_"))], sup=True,
       start=FM_ONE_WAY_START)}
<h3>Reading</h3>
{_ul(_parts_list(N, R1F, keys) + [
    _no_gain(N, [(R1F, "togl_minus_control"), (R1F, "togl_minus_gin")], "TOGL", "GIN and the capacity control"),
    _no_gain(N, [(R1F, "togl_minus_ridge_fm_mean"), (R1F, "gin_minus_ridge_fm_mean")], "The networks",
             "the linear probe on the slide-mean PCs"),
    "Superseded by 4.5."])}
<h3>Known flaws</h3>
{_ul(["One-way edges (found in 4.5).", "The PCA saw the held-out slides (label-free, transductive; section 6).",
      "Filtration–cell-type correlations of these maps: section 5."])}
<h3>Reproduce</h3>
{_repro(ctx, {"TOGL_VARIANT": "fm", "TOGL_SYM": "0 (one-way edges)", "mode": "run (INDEX over MODELS)"},
        ["gin", "togl", "control"],
        ["sbatch togl_fm_graphs.sbatch  # togl_fm_graphs.py 8 -> out/togl_fm/graphs, out/togl_fm/pca.npz",
         "sbatch togl_fm_train.sbatch   # array 0-44, GPU (L4): TOGL_VARIANT=fm togl_train.py run INDEX",
         "sbatch togl_fm_eval.sbatch    # TOGL_VARIANT=fm togl_eval.py -> out/togl_fm/results.json",
         "sbatch togl_fm_export.sbatch  # array 0-4: export -> out/togl_fm/filtrations",
         "sbatch togl_render_values.sbatch   # TOGL_SYM=0 togl_fm_render.py -> out/togl_fm/viewer"],
        ["out/togl_fm/results.json", "out/togl_fm/preds/", "out/togl_fm/filtrations/", "out/togl_fm/viewer/",
         "out/togl_fm/filtration_celltypes_summary.csv"], "togl-fm")}
{_runs_table(ctx, [("togl-fm", m) for m in ("gin", "togl", "control")], "", sup=True)}
"""


def exp_4_3(ctx) -> str:
    N = _N(ctx)
    keys = ["togl_regweak_minus_togl", "togl_regstrong_minus_togl", "togl_regstrong_minus_gin",
            "togl_regstrong_minus_control_regstrong", "control_regstrong_minus_control"]
    reg = (f"weak (λ_tv, λ_topo) = ({N(CFG + 'REGS.weak.0', '{:g}')}, {N(CFG + 'REGS.weak.1', '{:g}')}), strong "
           f"({N(CFG + 'REGS.strong.0', '{:g}')}, {N(CFG + 'REGS.strong.1', '{:g}')})")
    tables = "".join(
        _metrics_table(N, base, ["togl", "togl_regweak", "togl_regstrong", "control", "control_regstrong"],
                       f"Out-of-fold metrics, {VARIANT[v]}, one-way edges ({base.split('#')[0]}).", sup=True)
        + _paired_table(N, base, keys, f"Paired Spearman differences, {VARIANT[v]} ({base.split('#')[0]}).", sup=True)
        for v, base in (("comp", R1C), ("fm", R1F)))
    return f"""
{_status("Not recorded. The two strengths were fixed before training, with no tuning on held-out folds "
         "(<code>togl_config.py</code>); what result would count as success was not written down.")}
<p><strong>Why.</strong> Simon: \"regularize TOGL to look for bigger spatially continuous domains\"
(<code>togl_model.py</code>). Hypothesis (the report's phrasing of that request): maps made of larger, continuous
domains are easier to interpret and might carry the ring structure.</p>
<p><strong>What changed.</strong> Two penalties added to the loss, each per graph and filtration: <code>tv</code>, the
mean absolute difference of f over edges divided by the mean absolute deviation of f; <code>topo</code>, the share of
finite persistence outside the {N('togl_model.py#TOP_M', '{:d}')} longest bars. Strengths {reg}. Models: TOGL weak,
TOGL strong, and the capacity control with the strong <code>tv</code> penalty (it has no persistence).</p>
<h3>Results</h3>
{tables}
<h3>Domain metrics</h3>
{_domain_table(N, DM1, [(v, m) for v in ("comp", "fm") for m in ("togl", "togl_regstrong")],
               "Median over slides and filtrations (out/togl_domain_metrics.csv): unregularised vs strong v1.", sup=True)}
<h3>Example maps: the 8 filtrations of TOGL + strong regulariser v1</h3>
{_maps(ctx, V1F, [("Virchow2 graph (<code>fm_reg_filt_*</code>)", _layers("fm_reg_filt_")),
                  ("Composition graph (<code>comp_reg_filt_*</code>)", _layers("comp_reg_filt_"))], sup=True,
       start=FM_ONE_WAY_START)}
<h3>Reading</h3>
{_ul(_parts_list(N, R1C, ["togl_regstrong_minus_control_regstrong"]) + _parts_list(N, R1F, ["togl_regstrong_minus_control_regstrong"]) + [
    f"The regulariser did what its terms reward: the share of persistence outside the 10 longest bars "
    f"{_direction(N, DM1 + 'median(topo; variant=fm, model=togl)', DM1 + 'median(topo; variant=fm, model=togl_regstrong)')} from "
    f"{N(DM1 + 'median(topo; variant=fm, model=togl)', '{:.3f}')} to "
    f"{N(DM1 + 'median(topo; variant=fm, model=togl_regstrong)', '{:.3f}')} (Virchow2) and the number of long bars "
    f"{_direction(N, DM1 + 'median(n_long; variant=fm, model=togl)', DM1 + 'median(n_long; variant=fm, model=togl_regstrong)')} from "
    f"{N(DM1 + 'median(n_long; variant=fm, model=togl)', '{:g}')} to "
    f"{N(DM1 + 'median(n_long; variant=fm, model=togl_regstrong)', '{:g}')}.",
    "But it was gamed: <code>togl_model.py</code> records that version 1 was satisfied by \"near-constant maps with a "
    "few single-node pits\". This led to version 2 (4.4). Superseded by 4.5."])}
<h3>Known flaws</h3>
{_ul(["One-way edges (found in 4.5).", "The regulariser was gamed (above); strengths were not tuned."])}
<h3>Reproduce</h3>
{_repro(ctx, {"TOGL_VARIANT": "comp | fm", "TOGL_SYM": "0 (one-way edges)", "mode": "run_reg (INDEX over REG_MODELS)"},
        ["togl_regweak", "togl_regstrong", "control_regstrong"],
        ["sbatch togl_reg_train_comp.sbatch   # array 0-44, GPU: TOGL_VARIANT=comp togl_train.py run_reg INDEX",
         "sbatch togl_reg_train_fm.sbatch     # array 0-44, GPU: TOGL_VARIANT=fm",
         "sbatch togl_reg_eval_comp.sbatch    # -> out/togl/results.json;  sbatch togl_fm_eval.sbatch -> out/togl_fm/results.json",
         "sbatch togl_reg_export_comp.sbatch  # array 0-4: togl_train.py export_reg FOLD togl_regstrong",
         "sbatch togl_reg_export_fm.sbatch",
         "sbatch togl_domain_metrics.sbatch   # -> out/togl_domain_metrics.csv",
         "sbatch togl_render_values.sbatch    # -> fm_reg_* and comp_reg_* layers in out/togl_fm/viewer"],
        ["out/togl/results.json", "out/togl_fm/results.json", "out/togl*/filtrations_togl_regstrong/",
         "out/togl_domain_metrics.csv"], "togl-minimal, togl-fm", extra=["REGS", "REG_VERSION"])}
{_runs_table(ctx, [(GROUP[(v, False)], m) for v in ("comp", "fm")
                   for m in ("togl_regweak", "togl_regstrong", "control_regstrong")], "", sup=True)}
"""


def exp_4_4(ctx) -> str:
    N = _N(ctx)
    keys = ["togl_regv2_minus_togl", "togl_regv2_minus_gin", "togl_regv2_minus_control_regv2",
            "control_regv2_minus_control"]
    tables = "".join(
        _metrics_table(N, base, ["togl", "togl_regv2", "control", "control_regv2"],
                       f"Out-of-fold metrics, {VARIANT[v]}, one-way edges ({base.split('#')[0]}).", sup=True)
        + _paired_table(N, base, keys, f"Paired Spearman differences, {VARIANT[v]} ({base.split('#')[0]}).", sup=True)
        for v, base in (("comp", R1C), ("fm", R1F)))
    return f"""
{_status("Not recorded. Version 2 and its strengths were fixed before training (<code>togl_config.py</code>: \"fixed "
         "2026-11-29 before training\"); no success criterion was written down.")}
<p><strong>Why.</strong> Version 1 was gamed by flat maps with pits (4.3). Hypothesis: penalties that a flat bulk with
pits cannot satisfy yield genuinely large domains.</p>
<p><strong>What changed</strong> (<code>togl_model.py</code>, regularise=2): <code>tv</code> = log(1 + mean edge
difference / interquartile range of f), so a few extreme nodes no longer lower it; <code>topo</code> = 1 − (the
{N('togl_model.py#TOP_M', '{:d}')} largest area-weighted finite persistences) / (total finite persistence), each bar
weighted by min(1, basin / min_area) with min_area = 1 mm² (100 nodes on the 100 µm grid, 80 tiles on the 112 µm
graph; config comment). Strengths ({N(CFG + 'REGS.v2.0', '{:g}')}, {N(CFG + 'REGS.v2.1', '{:g}')}). Models: TOGL v2
and the capacity control with the v2 <code>tv</code> penalty.</p>
<h3>Results</h3>
{tables}
<h3>Domain metrics</h3>
{_domain_table(N, DM1, [(v, m) for v in ("comp", "fm") for m in ("togl", "togl_regstrong", "togl_regv2")],
               "Median over slides and filtrations (out/togl_domain_metrics.csv).", sup=True)}
<h3>The scan-stripe finding</h3>
<p>On the Virchow2 graph, the v2 maps looked striped along the image columns. <code>togl_stripe_check.py</code>
measures, on every 5th slide, how much of each map's variance the image column and the image row explain (R² of a
per-column / per-row mean), and the dominant period of the column profile of the v2 maps:</p>
{_stripe_table(N, ST1, ["PC1-4 raw", "togl", "togl_regstrong", "togl_regv2"],
               "Stripe check, one-way runs (out/togl_stripe_check.csv).", sup=True)}
<p>The image column explains a median {N(ST1 + 'value(r2_col_median; set=togl_regv2)', '{:.2f}')} of the variance
of the v2 maps, against {N(ST1 + 'value(r2_col_median; set=togl)', '{:.2f}')} for the unregularised maps and
{N(ST1 + 'value(r2_col_median; set=PC1-4 raw)', '{:.2f}')} for the embedding PCs themselves. The median dominant
period of the column profile is {N(ST1 + 'value(period_median_tiles; set=togl_regv2)', '{:.1f}')} tiles
({N(ST1 + 'value(period_median_um; set=togl_regv2)', '{:.0f}')} µm), but the spread is wide: the upper quartile is
{N(ST1 + 'value(period_q75_tiles; set=togl_regv2)', '{:.0f}')} tiles, so at least a quarter of the v2 maps have no
short period. Our reading, not tested further: the
regulariser rewards large smooth domains, and a weak column pattern in the tile embeddings (a scan-direction artefact,
not tissue) is a cheap way to produce them.</p>
<h3>Example maps: the 8 filtrations of TOGL + regulariser v2</h3>
{_maps(ctx, V1F, [("Virchow2 graph (<code>fm_regv2_filt_*</code>)", _layers("fm_regv2_filt_")),
                  ("Composition graph (<code>comp_regv2_filt_*</code>)", _layers("comp_regv2_filt_"))], sup=True,
       start=FM_ONE_WAY_START)}
<h3>Reading</h3>
{_ul(_parts_list(N, R1C, ["togl_regv2_minus_control_regv2"]) + _parts_list(N, R1F, ["togl_regv2_minus_control_regv2"]) + [
    "On the Virchow2 graph, the v2 domains follow the image columns in many maps (stripe check above) rather than "
    "tissue alone. Superseded by 4.5."])}
<h3>Known flaws</h3>
{_ul(["One-way edges (found in 4.5).", "Virchow2 scan stripes in the v2 maps (above; section 6).",
      "min_area and strengths fixed without tuning."])}
<h3>Reproduce</h3>
{_repro(ctx, {"TOGL_VARIANT": "comp | fm", "TOGL_SYM": "0 (one-way edges)", "mode": "run_reg2 (INDEX over REG2_MODELS)"},
        ["togl_regv2", "control_regv2"],
        ["sbatch togl_reg2_train_comp.sbatch   # array 0-29, GPU: TOGL_VARIANT=comp togl_train.py run_reg2 INDEX",
         "sbatch togl_reg2_train_fm.sbatch     # array 0-29, GPU: TOGL_VARIANT=fm",
         "sbatch togl_reg_eval_comp.sbatch; sbatch togl_fm_eval.sbatch   # -> results.json of both variants",
         "sbatch togl_reg2_export_comp.sbatch  # array 0-4: togl_train.py export_reg FOLD togl_regv2",
         "sbatch togl_reg2_export_fm.sbatch",
         "sbatch togl_domain_metrics.sbatch",
         "sbatch togl_stripe_check.sbatch      # TOGL_SYM=0 part -> out/togl_stripe_check.csv",
         "sbatch togl_render_values.sbatch"],
        ["out/togl*/filtrations_togl_regv2/", "out/togl_domain_metrics.csv", "out/togl_stripe_check.csv"],
        "togl-minimal, togl-fm", extra=["REGS", "REG_VERSION"])}
{_runs_table(ctx, [(GROUP[(v, False)], m) for v in ("comp", "fm") for m in ("togl_regv2", "control_regv2")], "",
             sup=True)}
"""


SYM_MODELS = ["gin", "togl", "control", "togl_regweak", "togl_regstrong", "control_regstrong", "togl_regv2",
              "control_regv2"]


def _shift(N) -> str:
    """How the edge fix moved the models' mean Spearman (counts of up / down over both graphs)."""
    up = down = 0
    for m in SYM_MODELS:
        for a, b in ((R1C, RSC), (R1F, RSF)):
            x, y = N.value(a + f"metrics.{m}.spearman.mean"), N.value(b + f"metrics.{m}.spearman.mean")
            if x is None or y is None:
                continue
            up += y > x
            down += y < x
    return (f"With symmetrised edges, the mean Spearman rose for {up} and fell for {down} of the "
            f"{up + down} model × graph pairs (table above): the fix changed single numbers in both directions.")


def _did_not_hold(N) -> list[str]:
    """Generated: one-way matched-control comparisons with a CI above 0, and what the same pair gave after the fix."""
    out = []
    for one, sym in ((R1C, RSC), (R1F, RSF)):
        for k in ("togl_minus_control", "togl_regstrong_minus_control_regstrong", "togl_regv2_minus_control_regv2"):
            if _ci_word(N, one + f"paired.{k}") != "above 0":
                continue
            w = _ci_word(N, sym + f"paired.{k}")
            out.append(f"The one-way run's {GRAPH_OF[one]} {_pair_label(k)} had a CI above 0, "
                       f"{_delta(N, one, k)}; after the fix it is {_delta(N, sym, k)}, and the CI {_ci_phrase(w)}"
                       + (": the result did not survive the fix." if w != "above 0" else "."))
    return out


def exp_4_5(ctx) -> str:
    N = _N(ctx)
    keys = ["togl_minus_gin", "togl_minus_control", "control_minus_gin", "togl_minus_ridge_composition_phase1",
            "gin_minus_ridge_composition_phase1", "togl_regweak_minus_togl", "togl_regstrong_minus_togl",
            "togl_regstrong_minus_gin", "togl_regstrong_minus_control_regstrong", "control_regstrong_minus_control",
            "togl_regv2_minus_togl", "togl_regv2_minus_gin", "togl_regv2_minus_control_regv2",
            "control_regv2_minus_control"]
    fm_keys = ["togl_minus_ridge_fm_mean", "gin_minus_ridge_fm_mean", "togl_minus_togl_comp", "gin_minus_gin_comp"]
    cmp_rows = []
    for m in SYM_MODELS:
        cmp_rows.append([MODEL[m]] + [N(b + f"metrics.{m}.spearman.mean") for b in (R1C, RSC, R1F, RSF)])
    tables = "".join(
        _metrics_table(N, base, SYM_MODELS + ["ridge_composition_phase1"] + (["ridge_fm_mean"] if v == "fm" else []),
                       f"Out-of-fold metrics, {VARIANT[v]}, symmetrised edges ({base.split('#')[0]}).")
        + _paired_table(N, base, keys + (fm_keys if v == "fm" else []),
                        f"Paired Spearman differences, {VARIANT[v]}, symmetrised ({base.split('#')[0]}).")
        for v, base in (("comp", RSC), ("fm", RSF)))
    return f"""
{_status("Not recorded: the rerun repeats 4.1–4.4 with corrected edges and the same settings; the 4.1 comparisons "
         "(TOGL vs GIN, TOGL vs capacity control) remain the ones named in <code>togl_config.py</code>.")}
<p><strong>What was found.</strong> The stored edge lists hold each grid edge once, in one direction (right and
down). PyTorch Geometric's GIN passes messages along directed edges, so in 4.1–4.4 each node aggregated only from its
left and upper neighbours. Persistence was not affected (union-find ignores direction), but every network saw a
one-sided neighbourhood. The fix (<code>togl_config.py</code>, <code>TOGL_SYM</code>, 2026-11-30, Simon):
with <code>TOGL_SYM=1</code>, <code>togl_train.py</code> symmetrises the edges at load time
(<code>to_undirected</code>, both directions) and writes every output to <code>out/&lt;name&gt;_sym</code>; the graph
files are shared.</p>
<p><strong>What changed.</strong> Only the edges. All 8 models of 4.1–4.4 were retrained on both graphs, with the same
splits, seeds and settings; their numbers here supersede those of 4.1–4.4.</p>
<h3>One-way vs symmetrised</h3>
{_tbl(["Model", "composition, one-way", "composition, symmetrised", "Virchow2, one-way", "Virchow2, symmetrised"],
      cmp_rows, "Mean out-of-fold Spearman with stage before and after the fix (out/togl*/results.json).")}
<h3>Results</h3>
{tables}
<h3>Domain metrics</h3>
{_domain_table(N, DMS, [(v, m) for v in ("comp", "fm") for m in ("togl", "togl_regstrong", "togl_regv2")],
               "Median over slides and filtrations, symmetrised runs (out/togl_domain_metrics_sym.csv).")}
<h3>Stripe check, symmetrised</h3>
{_stripe_table(N, STS, ["PC1-4 raw", "togl", "togl_regstrong", "togl_regv2"],
               "out/togl_stripe_check_sym.csv (GFL rows in 4.6 and 4.7).")}
<h3>Example maps: the 8 filtrations, symmetrised</h3>
{_maps(ctx, VS, [("Virchow2 graph, TOGL (<code>fm_filt_*</code>)", _layers("fm_filt_")),
                 ("Composition graph, TOGL (<code>comp_filt_*</code>)", _layers("comp_filt_")),
                 ("Virchow2 graph, TOGL + regulariser v2, symmetrised (<code>fm_regv2_filt_*</code>)",
                  _layers("fm_regv2_filt_")),
                 ("Virchow2 graph, TOGL + strong regulariser v1, symmetrised (<code>fm_reg_filt_*</code>)",
                  _layers("fm_reg_filt_"))], start=SYM_START)}
<p class="note">The composition-graph regularised maps of this rerun (<code>comp_reg_filt_*</code>,
<code>comp_regv2_filt_*</code>) are in the viewer; they are left out here for size.</p>
<h3>Reading</h3>
{_ul(_parts_list(N, RSC, ["togl_minus_gin", "togl_minus_control"]) + _parts_list(N, RSF, ["togl_minus_gin", "togl_minus_control"]) + [
    _shift(N),
    *_did_not_hold(N),
    _no_gain(N, [(b, k) for b in (RSC, RSF) for k in ("togl_minus_control", "togl_regstrong_minus_control_regstrong",
                                                      "togl_regv2_minus_control_regv2")],
             "TOGL (plain or regularised)", "its capacity control"),
    _no_gain(N, [(RSC, "togl_minus_ridge_composition_phase1"), (RSC, "gin_minus_ridge_composition_phase1"),
                 (RSF, "togl_minus_ridge_fm_mean"), (RSF, "gin_minus_ridge_fm_mean")], "GIN and TOGL",
             "the ridge baselines")])}
<h3>Known flaws</h3>
{_ul(["Many paired comparisons without correction (section 6).",
      "The regularised Virchow2 maps (v2) still show column stripes (table above)."])}
<h3>Reproduce</h3>
{_repro(ctx, {"TOGL_VARIANT": "comp | fm", "TOGL_SYM": "1", "mode": "run_all (INDEX over the 8 models); "
              "export_all (INDEX - 120 = 5·i + fold over togl, togl_regstrong, togl_regv2)"},
        SYM_MODELS,
        ["sbatch togl_sym_comp_a.sbatch   # array 0-89, GPU: TOGL_VARIANT=comp TOGL_SYM=1 togl_train.py run_all INDEX",
         "sbatch togl_sym_comp_b.sbatch   # array 90-134: 90-119 run_all, 120-134 export_all INDEX-120",
         "sbatch togl_sym_fm_a.sbatch; sbatch togl_sym_fm_b.sbatch   # the same with TOGL_VARIANT=fm",
         "sbatch togl_sym_post.sbatch     # eval of both variants, togl_domain_metrics.py, TOGL_SYM=1 togl_fm_render.py",
         "sbatch togl_stripe_check.sbatch # TOGL_SYM=1 part -> out/togl_stripe_check_sym.csv"],
        ["out/togl_sym/results.json", "out/togl_fm_sym/results.json", "out/togl_domain_metrics_sym.csv",
         "out/togl_fm_sym/viewer/", "out/togl_stripe_check_sym.csv"], "togl-minimal-sym, togl-fm-sym")}
{_runs_table(ctx, [(GROUP[(v, True)], m) for v in ("comp", "fm") for m in SYM_MODELS], "")}
"""


def _gfl_room(N) -> str:
    """Generated: a CI that includes 0 is no detected gain, and the upper CI limit bounds what is not excluded."""
    ks = [(b, "gfl_minus_gfl_values") for b in (RSC, RSF) if N.value(b + "paired.gfl_minus_gfl_values.ci.1") is not None]
    if not ks:
        return parts.NOT_RECORDED
    b, k = max(ks, key=lambda bk: N.value(bk[0] + f"paired.{bk[1]}.ci.1"))
    return ("We detect no added value from the connectivity of the learned filtrations over the distribution of their "
            "values; a CI that includes 0 is not proof of absence, and the upper CI limits leave room for gains up to "
            f"{N(b + f'paired.{k}.ci.1', '{:+.3f}')} ({GRAPH_OF[b]}).")


def exp_4_6(ctx) -> str:
    N = _N(ctx)
    keys = ["gfl_minus_gfl_values", "gfl_minus_gin", "gfl_values_minus_gin", "gfl_minus_ridge_composition_phase1"]
    tables = "".join(
        _metrics_table(N, base, ["gfl", "gfl_values", "gin", "ridge_composition_phase1"]
                       + (["ridge_fm_mean"] if v == "fm" else []),
                       f"Out-of-fold metrics, {VARIANT[v]}, symmetrised ({base.split('#')[0]}).")
        + _paired_table(N, base, keys + (["gfl_minus_ridge_fm_mean"] if v == "fm" else []),
                        f"Paired Spearman differences, {VARIANT[v]} ({base.split('#')[0]}).")
        for v, base in (("comp", RSC), ("fm", RSF)))
    return f"""
{_status("Recorded in <code>gfl_model.py</code>: <code>gfl_values</code> is \"the key control\" (GFL vs the same "
         "readout without connectivity); <code>togl_config.py</code> names the GIN and ridge baselines of the same "
         "output folder as the other comparisons. No threshold was recorded.")}
<p><strong>Why.</strong> In TOGL the persistence is added to node embeddings and then pooled, so the prediction can
ignore it. Simon asked for a readout in which the prediction passes only through the persistence diagrams (GFL,
2026-11-30). Hypothesis: if the topology of a learned filtration carries stage information, GFL beats the same readout
fed with the filtration values without their connectivity.</p>
<p><strong>What changed.</strong> The model (section 3: GFL and its values control); symmetrised edges; everything else
as in 4.5.</p>
<h3>Results</h3>
{tables}
<h3>Domain metrics and stripes</h3>
{_domain_table(N, DMS, [(v, m) for v in ("comp", "fm") for m in ("togl", "gfl")],
               "Median over slides and filtrations (out/togl_domain_metrics_sym.csv).")}
{_stripe_table(N, STS, ["togl", "gfl"], "out/togl_stripe_check_sym.csv.")}
<h3>Example maps: the 8 GFL filtrations</h3>
{_maps(ctx, VS, [("Virchow2 graph (<code>fm_gfl_filt_*</code>)", _layers("fm_gfl_filt_")),
                 ("Composition graph (<code>comp_gfl_filt_*</code>)", _layers("comp_gfl_filt_"))], start=SYM_START)}
<p class="note">The viewer also holds, per filtration, the persistence of the class born at each node
(<code>*_gfl_pers_*</code>) and each bar's signed contribution to the predicted stage (<code>*_gfl_attr_*</code>).</p>
<h3>Reading</h3>
{_ul(_parts_list(N, RSC, ["gfl_minus_gfl_values"]) + _parts_list(N, RSF, ["gfl_minus_gfl_values"]) + [
    _no_gain(N, [(RSC, "gfl_minus_gfl_values"), (RSF, "gfl_minus_gfl_values")], "GFL", "its key control"),
    _gfl_room(N)])}
<h3>Known flaws</h3>
{_ul(["Dimension 0 only (H1 in 4.7).", "Many comparisons without correction."])}
<h3>Reproduce</h3>
{_repro(ctx, {"TOGL_VARIANT": "comp | fm", "TOGL_SYM": "1", "mode": "run_gfl (INDEX over GFL_MODELS); export_gfl FOLD"},
        ["gfl", "gfl_values"],
        ["sbatch gfl_comp.sbatch   # array 0-34, GPU: 0-29 togl_train.py run_gfl INDEX; 30-34 export_gfl INDEX-30",
         "sbatch gfl_fm.sbatch     # the same with TOGL_VARIANT=fm",
         "sbatch togl_sym_post.sbatch   # eval, domain metrics, viewer layers"],
        ["out/togl_sym/results.json", "out/togl_fm_sym/results.json", "out/togl*_sym/filtrations_gfl/"],
        "togl-minimal-sym, togl-fm-sym")}
{_runs_table(ctx, [(GROUP[(v, True)], m) for v in ("comp", "fm") for m in ("gfl", "gfl_values")], "")}
"""


def _h1_split(ctx) -> str:
    """Which composition gfl_h01 / gfl_h1 tasks ran where, from the log names (logs/gfl_h1*_<job>_<task>.out)."""
    names = [p.name for p in (Path(ctx["root"]) / "logs").glob("gfl_h1*.out")]
    found = {}
    for n in names:
        m = re.match(r"^(gfl_h1(?:_cpu)?_(?:comp|fm))_(\d+)_(\d+)\.out$", n)
        if m:
            found.setdefault((m.group(1), m.group(2)), []).append(int(m.group(3)))
    if not found:
        return parts.NOT_RECORDED

    def rng(ts):
        ts = sorted(ts)
        out, a = [], ts[0]
        for p, q in zip(ts, ts[1:] + [None]):
            if q != p + 1:
                out.append(f"{a}" if a == p else f"{a}–{p}")
                a = q
        return ", ".join(out)

    return "; ".join(f"<code>{p}.sbatch</code> job {j}: task logs {rng(ts)}" for (p, j), ts in sorted(found.items()))


def exp_4_7(ctx) -> str:
    N = _N(ctx)
    keys = ["gfl_h01_minus_gfl_values", "gfl_h1_minus_gfl_values", "gfl_h01_minus_gfl", "gfl_h01_minus_gin",
            "gfl_h01_minus_ridge_composition_phase1"]
    tables = "".join(
        _metrics_table(N, base, ["gfl_h01", "gfl_h1", "gfl", "gfl_values", "gin"],
                       f"Out-of-fold metrics, {VARIANT[v]}, symmetrised ({base.split('#')[0]}).")
        + _paired_table(N, base, keys + (["gfl_h01_minus_ridge_fm_mean"] if v == "fm" else []),
                        f"Paired Spearman differences, {VARIANT[v]} ({base.split('#')[0]}).")
        for v, base in (("comp", RSC), ("fm", RSF)))
    return f"""
{_status("Not recorded beyond 4.6's: <code>gfl_values</code> remains \"the key control\"; <code>togl_eval.py</code> "
         "computes the H1 models against it, against GFL with H0 and against the baselines. No threshold was "
         "recorded.")}
<p><strong>Why.</strong> Rings of scar around nodules are dimension-1 features; H0 alone sees them only through the
complement. Simon asked for dimension-1 bars (2026-11-30). Hypothesis: enclosed regions of a learned filtration
(e.g. parenchyma enclosed by low-f septa) carry stage information beyond the values-only control.</p>
<p><strong>What changed.</strong> Two GFL models with H1 (section 3): <code>gfl_h01</code> (H0 + H1) and
<code>gfl_h1</code> (H1 only); everything else as in 4.6. H1 is computed by duality and tested against GUDHI
(section 3).</p>
<p><strong>Hardware.</strong> These runs mixed GPU and CPU: the GPU queue was busy (sbatch comments), so CPU copies of
the sbatch files ran the rest. On the composition graph, {N(RM + '_by_model.togl-minimal-sym.gfl_h01.hardware.NVIDIA L4', '{:d}')}
<code>gfl_h01</code> runs ran on an NVIDIA L4 GPU and {N(RM + '_by_model.togl-minimal-sym.gfl_h01.hardware.cpu', '{:d}')} on
CPU; <code>gfl_h1</code>: {N(RM + '_by_model.togl-minimal-sym.gfl_h1.hardware.cpu', '{:d}')} on CPU. On the Virchow2
graph, all ran on CPU ({N(RM + '_by_model.togl-fm-sym.gfl_h01.hardware.cpu', '{:d}')} and
{N(RM + '_by_model.togl-fm-sym.gfl_h1.hardware.cpu', '{:d}')}). Task logs: {_h1_split(ctx)} (tasks 0–14 are
<code>gfl_h01</code>, 15–29 <code>gfl_h1</code>, 30–34 the exports; a task with logs in two jobs was stopped in the
first and rerun in the second, and <code>run_metadata.json</code> keeps the later run). The same seeds were used on both, but GPU
and CPU runs need not give bit-identical results.</p>
<h3>Results</h3>
{tables}
<h3>Domain metrics and stripes</h3>
{"<p>Domain metrics: not computed for the H1 models (<code>out/togl_domain_metrics_sym.csv</code> has no "
 "<code>gfl_h01</code> or <code>gfl_h1</code> rows).</p>" if not N.value(DMS + "count(model=gfl_h01)") else
 _domain_table(N, DMS, [(v, "gfl_h01") for v in ("comp", "fm")], "out/togl_domain_metrics_sym.csv.")}
{_stripe_table(N, STS, ["gfl", "gfl_h01"], "out/togl_stripe_check_sym.csv.")}
<h3>Example maps: GFL with H0 + H1 (<code>gfl_h01</code>)</h3>
{_maps(ctx, VS, [("Virchow2 filtrations (<code>fm_gflh1_filt_*</code>)", _layers("fm_gflh1_filt_")),
                 ("Virchow2 enclosed regions: persistence of the largest enclosing H1 bar (<code>fm_gflh1_h1_*</code>)",
                  _layers("fm_gflh1_h1_")),
                 ("Composition filtrations (<code>comp_gflh1_filt_*</code>)", _layers("comp_gflh1_filt_")),
                 ("Composition enclosed regions (<code>comp_gflh1_h1_*</code>)", _layers("comp_gflh1_h1_"))],
       start=SYM_START)}
<p class="note">Only <code>gfl_h01</code> was exported (tasks 30–34); <code>gfl_h1</code> has no maps. The viewer also
holds the regions' signed contributions to the predicted stage (<code>*_gflh1_h1attr_*</code>).</p>
<h3>Reading</h3>
{_ul(_parts_list(N, RSC, ["gfl_h01_minus_gfl_values", "gfl_h1_minus_gfl_values"]) + _parts_list(N, RSF, ["gfl_h01_minus_gfl_values", "gfl_h1_minus_gfl_values"]) + [
    _no_gain(N, [(b, k) for b in (RSC, RSF) for k in ("gfl_h01_minus_gfl_values", "gfl_h1_minus_gfl_values")],
             "GFL with H1", "the key control"),
    _no_gain(N, [(RSC, "gfl_h01_minus_gfl"), (RSF, "gfl_h01_minus_gfl")], "Adding H1 to H0", "GFL with H0 alone")])}
<h3>Known flaws</h3>
{_ul(["Mixed GPU/CPU hardware within one model's runs (above).", "Many comparisons without correction.",
      "No maps of <code>gfl_h1</code>."])}
<h3>Reproduce</h3>
{_repro(ctx, {"TOGL_VARIANT": "comp | fm", "TOGL_SYM": "1",
              "mode": "run_gfl_h1 (INDEX over GFL_H1_MODELS); export_gfl_h1 FOLD"},
        ["gfl_h01", "gfl_h1"],
        ["sbatch gfl_h1_comp.sbatch       # array 0-34, GPU: 0-29 togl_train.py run_gfl_h1 INDEX; 30-34 export_gfl_h1 INDEX-30",
         "sbatch gfl_h1_cpu_comp.sbatch   # CPU copy (shortq), same tasks; used for the tasks the GPU job did not finish",
         "sbatch gfl_h1_cpu_fm.sbatch     # CPU, TOGL_VARIANT=fm (gfl_h1_fm.sbatch is the GPU version)",
         "sbatch togl_sym_post.sbatch     # eval, domain metrics, viewer layers",
         "sbatch togl_stripe_check.sbatch"],
        ["out/togl_sym/results.json", "out/togl_fm_sym/results.json", "out/togl*_sym/filtrations_gfl_h01/"],
        "togl-minimal-sym, togl-fm-sym")}
{_runs_table(ctx, [(GROUP[(v, True)], m) for v in ("comp", "fm") for m in ("gfl_h01", "gfl_h1")], "")}
"""


# --- 5. maps across experiments -----------------------------------------------------------------------------------

def _he_img(path: Path, slide: str) -> str:
    from PIL import Image

    if not path.exists():
        return f'<div class="no-ref">H&amp;E thumbnail {parts.NOT_RECORDED} ({parts.esc(path.name)} missing)</div>'
    im = Image.open(path).convert("RGB")
    if im.width > HE_W:
        im = im.resize((HE_W, round(im.height * HE_W / im.width)))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=80, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return (f'<img class="he" src="data:image/jpeg;base64,{b64}" width="{HE_W}" '
            f'alt="H&amp;E {parts.esc(slide)}">')


ROWS_5 = [  # (experiment, label, viewer folder, layer, superseded)
    ("4.1", "TOGL, composition, one-way", V1C, "filt_0", True),
    ("4.2", "TOGL, Virchow2, one-way", V1F, "fm_filt_0", True),
    ("4.3", "TOGL + reg. v1, Virchow2, one-way", V1F, "fm_reg_filt_0", True),
    ("4.4", "TOGL + reg. v2, Virchow2, one-way", V1F, "fm_regv2_filt_0", True),
    ("4.5", "TOGL, Virchow2, symmetrised", VS, "fm_filt_0", False),
    ("4.5", "TOGL, composition, symmetrised", VS, "comp_filt_0", False),
    ("4.5", "TOGL + reg. v2, Virchow2, symmetrised", VS, "fm_regv2_filt_0", False),
    ("4.6", "GFL H0, Virchow2", VS, "fm_gfl_filt_0", False),
    ("4.6", "GFL H0, composition", VS, "comp_gfl_filt_0", False),
    ("4.7", "GFL H0 + H1, Virchow2", VS, "fm_gflh1_filt_0", False),
    ("4.7", "GFL H0 + H1, composition", VS, "comp_gflh1_filt_0", False),
    ("4.7", "GFL H0 + H1, Virchow2, enclosed regions", VS, "fm_gflh1_h1_0", False),
]

CELLTYPES = ["Fibroblasts", "Lymphocytes", "Endothelial Cell", "Epithelial", "Macrophages", "Minor Stromal Cell",
             "log_density"]


def maps(ctx) -> str:
    N = _N(ctx)
    root = ctx["root"]
    blocks = []
    for _, r in _panel(ctx, first_only=False).iterrows():
        s, st = r["slide"], r["stage"]
        rows = [_map_pairs(ctx, VS, s, st, ["si_share"], prefix="<strong>Reference: stromal + immune share</strong> ")]
        for exp, lab, folder, layer, sup in ROWS_5:
            rows.append(_map_pairs(ctx, folder, s, st, [layer], sup=sup,
                                   prefix=f"<strong>{parts.esc(lab)} ({exp})</strong> "))
        blocks.append(f'<div class="contact"><h4>{parts.esc(s)} · stage {parts.esc(st)}</h4>'
                      f'{_he_img(root / "out" / "report_cache" / f"he_{s}.png", s)}'
                      f'<div class="map-grid">{"".join(rows)}</div></div>')
    ct_rows, srcs = [], []
    for c in CELLTYPES:
        srcs += [b + f"{f}({c})" for b in (CT1, CTS) for f in ("min", "max")]
        ct_rows.append([parts.esc(c)] + [f"{N(b + f'min({c})', '{:+.2f}')} to {N(b + f'max({c})', '{:+.2f}')}"
                                         for b in (CT1, CTS)])
    big_src = max((s for s in srcs if N.value(s) is not None), key=lambda s: abs(N.value(s)), default=None)
    big = (N(big_src, "{:+.2f}") + f" ({parts.esc(big_src.split('#')[1])}, {big_src.split('/')[1]})" if big_src
           else parts.NOT_RECORDED)
    bv = abs(N.value(big_src)) if big_src else None
    ct_reading = ("below the |ρ| of 0.5 this report takes as \"follows closely\" (a threshold chosen for this "
                  "sentence, not fixed in advance), so no Virchow2 filtration follows a single cell type closely, in "
                  "either run; the filtrations are not re-expressions of one composition feature."
                  if bv is not None and bv < 0.5 else
                  "at or above the |ρ| of 0.5 this report takes as \"follows closely\" (a threshold chosen for this "
                  "sentence), so at least one filtration follows a cell type closely; see the viewer for which.")
    return f"""
<p>The full panel (<code>report/panel_phase2.csv</code>): 3 slides per stage drawn at random from the benchmark slides
with seed {N('report/panel.py#SEED_PHASE2', '{:d}')} (<code>report/panel.py</code>) before any figure of this report was
made; {N('report/panel_phase2.csv#count()', '{:d}')} slides. Per slide: the H&amp;E thumbnail, the fixed stromal +
immune share of Phase 1 as reference (cohort scaling over all benchmark slides), and filtration 1 of each experiment's
model (filtration 1 is shown for every experiment because it is the first, not because it looks best; all 8 are in the
viewer). Rows: 4.1 on the composition graph; 4.2–4.4 on the Virchow2 graph only (their composition-graph maps are in
the experiment sections and the viewer); 4.5–4.7 on both graphs, with the v2-regularised Virchow2 maps of 4.5 and the
H1 enclosed regions of 4.7. Learned layers use the cohort of slides held out by the same fold model. Figures of
4.1–4.4 are one-way-edge runs and labelled as superseded. Viewer: <code>{SYM_START}</code> (symmetrised) or
<code>{FM_ONE_WAY_START}</code> / <code>{COMP_ONE_WAY_START}</code> (one-way).</p>
<p class="note">Filtrations have no fixed sign: a model can mark scar high or low, and filtration j of one fold model is
unrelated to filtration j of another, so compare patterns, not colours, across slides of different folds.</p>
{"".join(blocks)}
<h3>Filtrations and cell types</h3>
<p><code>togl_fm_render.py</code> correlates each Virchow2 TOGL filtration (unregularised) with the cell-type shares of
the composition graph at the tile centres, per slide (Spearman ρ), and summarises the median ρ over slides per fold
model and filtration ({N(CTS + 'count()', '{:d}')} fold × filtration pairs). The table shows the range of these
medians for the cell types that bear on scar and parenchyma:</p>
{_tbl(["Feature", "one-way (4.2): range of median ρ", "symmetrised (4.5): range of median ρ"], ct_rows,
      "out/togl_fm/filtration_celltypes_summary.csv and out/togl_fm_sym/filtration_celltypes_summary.csv: minimum to "
      "maximum over fold models and filtrations of the median Spearman ρ over slides.")}
<p>The largest median |ρ| in the table is {big}: {ct_reading}</p>
<h3>Stripe check</h3>
{_stripe_table(N, STS, ["PC1-4 raw", "togl", "togl_regstrong", "togl_regv2", "gfl", "gfl_h01"],
               "Symmetrised runs (out/togl_stripe_check_sym.csv); the one-way table is in 4.4.")}
<h3>Domain metrics across experiments (symmetrised)</h3>
{_domain_table(N, DMS, [(v, m) for v in ("comp", "fm") for m in ("togl", "togl_regstrong", "togl_regv2", "gfl")],
               "out/togl_domain_metrics_sym.csv.")}
"""


# --- 6. known issues ----------------------------------------------------------------------------------------------

def known_issues(ctx) -> str:
    N = _N(ctx)
    n_cmp = sum(len((N.value(b + "paired") or {})) for b in (RSC, RSF))
    return _ul([
        "<strong>One-way edges before 4.5.</strong> The numbers and maps of 4.1–4.4 come from GIN layers that saw only "
        "left and upper neighbours; they are kept and labelled as superseded; 4.5 reruns every model.",
        f"<strong>Virchow2 scan stripes in the v2 maps.</strong> {N(STS + 'value(stripe_share; set=togl_regv2)', '{:.0%}')} "
        f"of the symmetrised v2 Virchow2 maps have an image-column R² above 0.5 (one-way: "
        f"{N(ST1 + 'value(stripe_share; set=togl_regv2)', '{:.0%}')}), against "
        f"{N(STS + 'value(stripe_share; set=PC1-4 raw)', '{:.0%}')} for the first PCs themselves (4.4).",
        "<strong>PCA fitted on all slides.</strong> The Virchow2 PCA is label-free but transductive: held-out slides "
        "contributed tiles to it (section 2).",
        f"<strong>Many comparisons without correction.</strong> The two current results files hold {n_cmp} paired "
        "comparisons; single CIs that exclude 0 are expected by chance and are not read as findings.",
        "<strong>Mixed GPU/CPU hardware within the H1 runs</strong> (4.7): the same model's runs ran on both.",
        "<strong>Regulariser v1 was gamed</strong> by flat maps with pits (4.3, <code>togl_model.py</code>).",
        "<strong>The prompt's primary comparison and the stability analysis were not run</strong> (section 1); maps "
        "come from one fold model per slide.",
        "<strong>No decision criterion was recorded</strong> for 4.3, 4.4 and 4.5; 4.7 has only the key control "
        "carried over from 4.6 (section 1).",
        "<strong>Code provenance.</strong> The code as it was at run time was not recorded; the reproduce blocks cite the "
        "commit this report was built from and the settings that select each run.",
        "<strong><code>togl_report.md</code> is outdated</strong>: written after 4.1, it says the study may not use "
        "the GPU partition and used 0 GPU-hours; later runs used L4 GPUs (training-run tables).",
    ])


# --- A. reproducibility -------------------------------------------------------------------------------------------

def _venv_packages(root: Path, venv: str) -> str:
    """Installed distributions of another venv, from its dist-info folder names (no import)."""
    sp = sorted((root / venv / "lib").glob("python*/site-packages"))
    if not sp:
        return parts.NOT_RECORDED
    pk = []
    for d in sorted(sp[0].glob("*.dist-info")):
        m = re.match(r"^(.+?)-([^-]+)\.dist-info$", d.name)
        if m:
            pk.append(f"{m.group(1).lower()}=={m.group(2)}")
    return "\n".join(pk) or parts.NOT_RECORDED


def reproduce(ctx) -> str:
    N = _N(ctx)
    root = ctx["root"]
    meta = ctx["meta"]
    tot = []
    for g in ("togl-minimal", "togl-fm", "togl-minimal-sym", "togl-fm-sym"):
        if (meta.get("_summary") or {}).get(g) is None:
            tot.append([f"<code>{g}</code>", parts.missing_html(), "", ""])
            continue
        hw = "; ".join(f"{parts.esc(h)}: {N(RM + f'_summary.{g}.hardware.{h}', '{:d}')}"
                       for h in meta["_summary"][g].get("hardware", {}))
        tot.append([f"<code>{g}</code>", N(RM + f"_summary.{g}.n_runs", "{:d}"), hw, N(RM + f"_summary.{g}.hours", "{:.1f}")])
    req = {f: ((root / f).read_text() if (root / f).exists() else parts.NOT_RECORDED)
           for f in ("requirements.txt", "requirements-gpu.txt")}
    return f"""
<p>Each experiment section ends with its reproduce block and training-run table. Report-wide:</p>
<h3>Compute per W&amp;B group</h3>
{_tbl(["W&amp;B group", "runs", "hardware (runs)", "hours"], tot,
      "report/run_metadata.json (training logs, else W&amp;B): wall-clock training time per run, summed; export "
      "retraining, evaluation and rendering are not included.")}
<h3>Environment</h3>
<p>CPU jobs use the study venv <code>gtex-liver-topo-gnn/.venv</code> (Python {parts.esc(sys.version.split()[0])} at
build time), GPU jobs <code>.venv-gpu</code>; pinned in <code>requirements.txt</code> and
<code>requirements-gpu.txt</code>. The viewer runs in <code>gtex-liver-chromatic-domains/.venv</code>.</p>
<details><summary>requirements.txt</summary><pre>{parts.esc(req['requirements.txt'])}</pre></details>
<details><summary>requirements-gpu.txt</summary><pre>{parts.esc(req['requirements-gpu.txt'])}</pre></details>
<details><summary>Packages installed in .venv (the build venv, captured at build time)</summary>
<pre>{parts.esc(_installed())}</pre></details>
<details><summary>Packages installed in .venv-gpu (dist-info folders, captured at build time)</summary>
<pre>{parts.esc(_venv_packages(root, '.venv-gpu'))}</pre></details>
<h3>Data sources</h3>
{_ul([
    "Cells (composition graph): <code>/nobackup/lab_rendeiro/projects/topocyte/topocyte_data/gtex_tissues/liver/"
    "gtex_liver_cells.h5ad</code>.",
    "Virchow2 tile embeddings and tiles: <code>virchow2_tiles.h5ad</code> and <code>tiles.gpd</code> of the histopath "
    "pipeline per slide (<code>togl_fm_graphs.py</code>).",
    "H&amp;E: <code>/nobackup/lab_rendeiro/projects/histopath/data/gtex/svs</code>.",
    "Labels, groups and splits: <code>phase1_ordinal.csv</code>, <code>phase1_groups.csv</code>, "
    "<code>out/togl/splits.csv</code> (SHA-256 in each reproduce block).",
])}
<h3>Rebuild this report</h3>
<pre class="repro-cmd">cd gtex-liver-topo-gnn
../gtex-liver-chromatic-domains/.venv/bin/python report/thumbnails.py   # once: H&amp;E thumbnails -> out/report_cache/
sbatch report/fetch_run_metadata.sbatch      # once: report/run_metadata.json (training logs, then W&amp;B)
sbatch togl_stripe_check.sbatch              # out/togl_stripe_check.csv, out/togl_stripe_check_sym.csv
sbatch togl_scores.sbatch                    # out/scores.csv (stage counts; must include every complete model)
sbatch report/build_report.sbatch phase2     # -> report_phase2.html; refuses while a model or export is incomplete</pre>
<h3>Open the viewer on this report's layers</h3>
<pre class="repro-cmd">cd gtex-liver-topo-gnn && bash start_togl_fm_viewer.sh            # symmetrised runs (4.5-4.7), port 8766
# or: bash start_togl_fm_viewer.sh togl_fm (4.2-4.4, one-way)  /  bash start_togl_viewer.sh (4.1)
share-port 8766                              # on the cluster; then run the printed command on the laptop</pre>
<p>Then open <code>{parts.esc(ctx['base'])}</code>; the "view in viewer" links point there.</p>
"""


SECTIONS = {
    "verdict": verdict, "status": status, "data": data, "methods": methods,
    "exp-4-1": exp_4_1, "exp-4-2": exp_4_2, "exp-4-3": exp_4_3, "exp-4-4": exp_4_4,
    "exp-4-5": exp_4_5, "exp-4-6": exp_4_6, "exp-4-7": exp_4_7,
    "maps": maps, "known-issues": known_issues, "reproduce": reproduce,
}
