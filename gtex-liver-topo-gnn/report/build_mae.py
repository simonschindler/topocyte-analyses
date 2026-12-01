"""The MAE summary page: report_mae.html at the study root, from out/mae/mae.csv (report/mae.py).

    python report/build_mae.py        (from the study folder; or sbatch report/build_mae.sbatch)

Every number on the page is read from out/mae/mae.csv; the figures are matplotlib SVG inlined as text.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parent
if str(STUDY) not in sys.path:
    sys.path.insert(0, str(STUDY))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from report import parts  # noqa: E402
from report.build_report import FONTS, STYLE  # noqa: E402
from report.phase2_sections import MODEL, VARIANT  # noqa: E402
from togl_config import N_BOOT  # noqa: E402

TITLE = "Phase 2 models: stage prediction error (MAE)"
GRAPHS = ("comp", "fm")
SUPERSEDED = "one-way edges, superseded by 4.5"
NO_CONTROL = ("togl_regweak",)
plt.rcParams.update({"svg.fonttype": "none", "font.family": "sans-serif", "font.size": 9})
SYM_C, ONEWAY_C, RIDGE_C, REF_C = "#8a2f4f", "#a9b2ae", "#6f8f86", "#1d2422"


def _f(v) -> str:
    return f"{v:.3f}"


def _label(model: str) -> str:
    return MODEL.get(model, model)


# Figure 3's row labels: the topological model only (its matched control is named in the title and the table)
SHORT = {"togl": "TOGL", "togl_regstrong": "TOGL reg v1 strong", "togl_regv2": "TOGL reg v2", "gfl": "GFL H0",
         "gfl_h01": "GFL H0+H1", "gfl_h1": "GFL H1"}


def short_label(model: str) -> str:
    return SHORT.get(model, model)


def _svg(fig) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    text = buf.getvalue()
    text = text[text.index("<svg"):]
    # scale to the reading column (the viewBox keeps the aspect ratio)
    return text.replace("<svg ", '<svg style="width:100%;height:auto" ', 1)


def _fig_box(id_: str, svg: str, caption: str) -> str:
    # matplotlib draws dark ink on white: the figure keeps a white card in the dark theme too
    return (f'<figure id="{id_}"><div style="background:#fff;padding:8px;border-radius:4px;overflow-x:auto">{svg}'
            f"</div><figcaption>{caption}</figcaption></figure>")


def _ref(df, graph) -> float | None:
    r = df[(df.kind == "reference") & (df.graph == graph)]
    return None if r.empty else float(r["value"].iloc[0])


def fig_overall(df: pd.DataFrame) -> str:
    ov = df[df.kind == "overall"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * max(ov.groupby("graph").model.nunique().max(), 4) + 1.2),
                             sharex=True)
    for ax, graph in zip(axes, GRAPHS):
        g = ov[ov.graph == graph]
        order = (g[g.run == "sym"].sort_values("value", ascending=False).model.tolist()
                 + [m for m in g[g.run == "oneway"].model if m not in set(g[g.run == "sym"].model)])
        ypos = {m: i for i, m in enumerate(order)}
        for run, off, colour, lab in (("sym", 0.12, SYM_C, "symmetrised edges"),
                                      ("oneway", -0.12, ONEWAY_C, SUPERSEDED)):
            r = g[g.run == run]
            for k, row in enumerate(r.itertuples()):
                c = RIDGE_C if row.model.startswith("ridge") else colour
                y = ypos[row.model] + (0 if row.model.startswith("ridge") else off)
                # a percentile CI need not contain the estimate: never a negative bar length
                xerr = [[max(row.value - row.lo, 0.0)], [max(row.hi - row.value, 0.0)]]
                ax.errorbar(row.value, y, xerr=xerr, fmt="o", color=c,
                            ms=4, lw=1.2, label=lab if k == 0 else None)
        ref = _ref(df, graph)
        if ref is not None:
            ax.axvline(ref, color=REF_C, ls="--", lw=1, label=f"always predict stage 0 (MAE {_f(ref)})")
        ax.set_yticks(range(len(order)), [_label(m) for m in order])
        ax.set_title(VARIANT.get(graph, graph))
        ax.set_xlabel("MAE (stages), 95% CI")
        ax.grid(axis="x", color="#e5e5e5")
        ax.legend(loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    return _svg(fig)


def stage_colours(df: pd.DataFrame) -> dict[str, tuple]:
    """One colour per model, the same in both panels of Figure 2 (tab20, dark shades first so neighbours differ)."""
    models = sorted(set(df[(df.kind == "stage") & (df.run == "sym")].model))
    cmap = plt.get_cmap("tab20")
    order = list(range(0, 20, 2)) + list(range(1, 20, 2))
    return {m: cmap(order[i % 20]) for i, m in enumerate(models)}


def fig_stage(df: pd.DataFrame) -> str:
    st = df[(df.kind == "stage") & (df.run == "sym")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    colours = stage_colours(df)
    for ax, graph in zip(axes, GRAPHS):
        g = st[st.graph == graph]
        stages = sorted(g.stage.dropna().unique())
        x = {s: i for i, s in enumerate(stages)}
        n = g.groupby("stage").n_slides.first()
        for model, mg in sorted(g.groupby("model"), key=lambda t: t[0]):
            mg = mg.sort_values("stage")
            ridge = model.startswith("ridge")
            ax.plot([x[s] for s in mg.stage], mg.value, marker="o", ms=3, lw=1.2 if not ridge else 1.6,
                    ls="--" if ridge else "-", color=colours[model], label=_label(model))
        ax.set_xticks(range(len(stages)), [f"stage {s:g}\n(n={int(n[s])})" for s in stages])
        ax.set_title(VARIANT.get(graph, graph))
        ax.set_ylabel("MAE among the slides of that stage")
        ax.grid(axis="y", color="#e5e5e5")
    # one legend for both panels, below them (every model's colour is the same in both)
    handles = {lb: h for ax in axes for h, lb in zip(*ax.get_legend_handles_labels())}
    fig.tight_layout()
    fig.legend(handles.values(), handles.keys(), loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, fontsize=7,
               frameon=False)
    return _svg(fig)


def fig_paired(df: pd.DataFrame) -> str:
    out = []
    for graph in GRAPHS:
        p = df[(df.kind == "paired") & (df.graph == graph) & (df.run == "sym")]
        rows = [{"label": short_label(r.model), "delta": r.value, "lo": r.lo, "hi": r.hi} for r in p.itertuples()]
        if rows:
            out.append(parts.forest_svg(rows, f"ΔMAE against its matched control, {VARIANT.get(graph, graph)}"))
    return "".join(out)


def _tables(df: pd.DataFrame) -> str:
    ov = df[df.kind == "overall"].copy()
    ov["edges"] = np.where(ov.run == "sym", "symmetrised", SUPERSEDED)
    t1 = pd.DataFrame({"graph": ov.graph.map(VARIANT), "edges": ov.edges, "model": ov.model.map(_label),
                       "MAE": ov.value, "CI low": ov.lo, "CI high": ov.hi, "slides": ov.n_slides.astype(int)})
    out = [parts.table(t1.sort_values(["graph", "edges", "MAE"]), "MAE per model (mean over 3 repeats, 95% CI)",
                       {"MAE": _f, "CI low": _f, "CI high": _f, "slides": "{:d}"})]
    pr = df[df.kind == "paired"]
    t2 = pd.DataFrame({"graph": pr.graph.map(VARIANT),
                       "edges": np.where(pr.run == "sym", "symmetrised", SUPERSEDED),
                       "comparison": [f"{_label(a)} − {_label(b)}" for a, b in zip(pr.model, pr.other)],
                       "ΔMAE": pr.value, "CI low": pr.lo, "CI high": pr.hi})
    out.append(parts.table(t2, "Paired ΔMAE against the matched control (negative = the topological model errs less)",
                           {"ΔMAE": _f, "CI low": _f, "CI high": _f}))
    st = df[df.kind == "stage"]
    t3 = st.pivot_table(index=["graph", "run", "model"], columns="stage", values="value").reset_index()
    t3.columns = [c if isinstance(c, str) else f"stage {c:g}" for c in t3.columns]
    t3["graph"] = t3.graph.map(VARIANT)
    t3["run"] = np.where(t3.run == "sym", "symmetrised", SUPERSEDED)
    t3["model"] = t3.model.map(_label)
    out.append(parts.table(t3.rename(columns={"run": "edges"}), "MAE by true stage",
                           {c: _f for c in t3.columns if c.startswith("stage")}))
    inc = df[df.kind == "incomplete"]
    if not inc.empty:
        t4 = pd.DataFrame({"graph": inc.graph.map(VARIANT), "edges": np.where(inc.run == "sym", "symmetrised",
                                                                              SUPERSEDED),
                           "model": inc.model.map(_label), "status": "incomplete (a repeat or fold is missing)"})
        out.append(parts.table(t4, "Models left out: incomplete predictions"))
    return "".join(out)


def _missing_stages(df: pd.DataFrame) -> str:
    present = {int(s) for s in df[df.kind == "stage"].stage.dropna()}
    missing = [s for s in range(0, max(present) + 1) if s not in present] if present else []
    if not missing:
        return ""
    return " There are no slides of " + " or ".join(f"stage {s}" for s in missing) + " in this cohort."


def render(df: pd.DataFrame, stamp: dict, n_boot: int = N_BOOT) -> str:
    css = STYLE.read_text()
    refs = "; ".join(f"{VARIANT.get(g, g)}: {_f(r)}" for g in GRAPHS if (r := _ref(df, g)) is not None)
    noctl = sorted(set(df[(df.kind == "overall") & df.model.isin(NO_CONTROL)].model))
    noctl_html = (f'<p class="note">{", ".join(parts.esc(_label(m)) for m in noctl)}: no matched control '
                  "(no control was trained at that regulariser strength), so no ΔMAE.</p>") if noctl else ""
    header = (f'<header><p class="eyebrow">gtex-liver-topo-gnn · Phase 2 summary</p><h1>{parts.esc(TITLE)}</h1>'
              f"{parts.stamp_html(stamp)}"
              "<p>MAE is the mean over slides of |predicted stage − true stage|, on the raw prediction (not clipped to "
              f"0–4), averaged over the 3 cross-validation repeats; the 95% CIs resample slides ({n_boot} draws). "
              f"Always predicting stage 0 gives MAE {parts.esc(refs)}: most slides are stage 0.</p>"
              "<p>All models (graph models and ridge baselines) were trained with stage-balanced weights, which "
              "favour the rare fibrotic stages. On this mostly stage-0 cohort that is expected to raise the MAE "
              "(not tested: no model was trained without the weights); the stage-0 column of the table shows how "
              "much of each model's error falls on stage-0 slides.</p>"
              "<p class=\"note\">Phase 1 fitted no stage predictor (single-statistic tests and two nodular-vs-control "
              "models), so it has no MAE and is not on this page.</p></header>")
    s1 = _fig_box("fig-overall", fig_overall(df),
                  "Figure 1. MAE per model, dot = mean over repeats, bar = 95% CI. Coloured: symmetrised edges "
                  f"(current); grey: {SUPERSEDED}. Ridge baselines in green-grey. Dashed: always predict stage 0.")
    s2 = _fig_box("fig-stage", fig_stage(df),
                  "Figure 2. MAE among the slides of each true stage (symmetrised runs and ridge baselines)."
                  + _missing_stages(df))
    s3 = (f'<figure id="fig-paired">{fig_paired(df)}<figcaption>Figure 3. Paired ΔMAE of each topological model '
          "against its matched control, symmetrised runs (negative = the topological model errs less); the one-way "
          "pairs are in the table.</figcaption></figure>" + noctl_html)
    rebuild = ("<p>From <code>gtex-liver-topo-gnn/</code>: <code>sbatch report/mae_compute.sbatch</code> "
               "(ridge baselines and out/mae/mae.csv), then <code>sbatch report/build_mae.sbatch</code>.</p>")
    body = (f'<section id="overall"><h2>1. Overall MAE</h2>{s1}</section>'
            f'<section id="stage"><h2>2. MAE by true stage</h2>{s2}</section>'
            f'<section id="paired"><h2>3. Topological model against its control</h2>{s3}</section>'
            f'<section id="tables"><h2>4. All values</h2>{_tables(df)}</section>'
            f'<section id="rebuild"><h2>5. Rebuild</h2>{rebuild}</section>')
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{parts.esc(TITLE)}</title>"
            f'<link rel="stylesheet" href="{FONTS}">'
            f"<style>\n{css}</style></head>\n<body><main>\n{header}\n{body}\n</main></body></html>\n")


def main() -> Path:
    df = pd.read_csv(STUDY / "out" / "mae" / "mae.csv")
    st = parts.stamp(REPO)  # before writing, so the page being written cannot mark the tree dirty
    out = STUDY / "report_mae.html"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(render(df, st), encoding="utf-8")
    try:
        parts.check_size(tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)
    print(f"wrote {out}; stamp: commit {st['commit']}, dirty {st['dirty']}")
    return out


if __name__ == "__main__":
    main()
