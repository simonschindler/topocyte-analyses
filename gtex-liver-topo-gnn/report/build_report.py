"""Build the self-contained HTML report of one phase from the output files (spec 6; docs/superpowers/specs/
2026-11-30-experiment-reports-design.md).

    python report/build_report.py phase1|phase2 [--out PATH]      (from the study folder; or sbatch
    report/build_report.sbatch phase1|phase2)

Writes report_phase1.html / report_phase2.html at the study root. The page is one file: CSS inlined, figures as
inline SVG or base64 PNG. Reads only files under the study folder (out/, report/), never W&B or the network.

The manifest of each phase (manifest(phase)) lists its sections, in order, and their sources. A section's "render"
is a function ctx -> HTML body (Tasks 9 and 10 fill them); without one the section shows a placeholder.
Phase 2 refuses to build if a model of its manifest lacks a complete results.json entry, or an export folder in it
is missing (spec 10: no partial-results path).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parent
if str(STUDY) not in sys.path:  # run as a script: make `report` and `field_layers` importable
    sys.path.insert(0, str(STUDY))

import pandas as pd  # noqa: E402

from report import parts  # noqa: E402
from report import phase1_sections  # noqa: E402
from report import phase2_sections  # noqa: E402

STYLE = Path(__file__).with_name("style.css")
FONTS = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:"
         "wght@500;600&family=IBM+Plex+Mono:wght@400;500&display=swap")


class BuildRefused(RuntimeError):
    """An input the manifest expects is missing or incomplete."""


# Models expected in each Phase 2 results.json (complete_runs == REPEATS and a metrics entry). REPEATS is
# togl_config.REPEATS (not imported: togl_config reads TOGL_* environment variables at import).
REPEATS = 3
_TOGL_MODELS = ["gin", "togl", "control", "togl_regweak", "togl_regstrong", "control_regstrong", "togl_regv2",
                "control_regv2", "ridge_composition_phase1"]
_GFL_MODELS = ["gfl", "gfl_values", "gfl_h01", "gfl_h1"]  # togl_config.GFL_MODELS + GFL_H1_MODELS

_P2_START = ("cd gtex-liver-topo-gnn && bash start_togl_fm_viewer.sh [togl_fm_sym|togl_fm]   "
             "(one-way composition runs: bash start_togl_viewer.sh); then share-port 8766 and run the printed "
             "command on the laptop")
_P1_START = ("cd gtex-liver-topo-gnn && bash start_phase1_viewer.sh; then share-port 8767 on the cluster and, on "
             "the laptop: " + phase1_sections.TUNNEL)


def _sec(id_, title, sources, **extra):
    return {"id": id_, "title": title, "sources": sources, "render": None, **extra}


def _with_renders(sections, renders):
    for sec in sections:
        sec["render"] = renders.get(sec["id"])
    return sections


def manifest(phase: str) -> dict:
    """The sections and sources of one report. Paths are relative to the study folder."""
    if phase == "phase1":
        return {
            "phase": "phase1",
            "title": "Liver scar topology: Phase 0, Phase 1 and Phase 1b",
            "eyebrow": "GTEx liver · fixed persistent homology · NO-GO",
            "output": "report_phase1.html",
            "viewer": {"base": "http://127.0.0.1:8767/", "start": _P1_START},
            "panel": "report/panel_phase1.csv",
            "run_metadata": "report/run_metadata.json",
            "strict": False,  # Phase 1 is complete; missing inputs are reported, not refused
            "repeats": None,
            "results": [],
            "result_files": ["out/phase1/results.json", "out/phase1b/results.json"],
            "exports": ["out/phase1/viewer"],
            "sections": _with_renders([
                _sec("verdict", "0. Verdict", ["out/phase1/results.json", "out/phase1b/results.json"]),
                _sec("question", "1. Question and go/no-go criteria",
                     ["togl_liver_benchmark_agent_prompt.md (4.7)", "phase1_config.py"]),
                _sec("cohort", "2. Cohort, labels, scar proxy, development set, groups",
                     ["phase0_report.md", "phase1_groups.csv", "dev_set.csv"]),
                _sec("methods", "3. Methods", ["phase1_report.md", "phase1_config.py"]),
                _sec("results", "4. Results: tests 1–8", ["out/phase1/results.json"]),
                _sec("contact-sheet", "5. Contact sheet",
                     ["report/panel_phase1.csv", "out/phase1/viewer", "out/report_cache"],
                     maps={"folder": "out/phase1/viewer", "layers": ["stromal_immune_frac", "h1_region_pers"]}),
                _sec("phase1b", "6. Phase 1b: VLM collagen field", ["out/phase1b/results.json", "phase1b_report.md",
                                                                   "phase1b_plan.md"]),
                _sec("known-issues", "7. Known issues and what was not done", ["out/phase1/display_check.csv"]),
                _sec("reproduce", "A. Reproducibility", ["report/run_metadata.json", "phase1_config.py"]),
            ], phase1_sections.SECTIONS),
        }
    if phase == "phase2":
        superseded = "4.5 (symmetrised edges)"
        return {
            "phase": "phase2",
            "title": "Liver scar topology: Phase 2, learned filtrations",
            "eyebrow": "GTEx liver · TOGL and GFL · exploratory",
            "output": "report_phase2.html",
            "viewer": {"base": parts.PHASE2_BASE, "start": _P2_START},
            "panel": "report/panel_phase2.csv",
            "run_metadata": "report/run_metadata.json",
            "strict": True,
            "repeats": REPEATS,
            "results": [
                {"path": "out/togl/results.json", "models": _TOGL_MODELS},
                {"path": "out/togl_fm/results.json", "models": _TOGL_MODELS + ["ridge_fm_mean"]},
                {"path": "out/togl_sym/results.json", "models": _TOGL_MODELS + _GFL_MODELS},
                {"path": "out/togl_fm_sym/results.json", "models": _TOGL_MODELS + _GFL_MODELS + ["ridge_fm_mean"]},
            ],
            "result_files": ["out/togl_domain_metrics.csv", "out/togl_domain_metrics_sym.csv",
                             "out/togl_stripe_check.csv", "out/togl_stripe_check_sym.csv", "out/togl_fm/pca.npz"],
            "exports": [
                "out/togl/viewer", "out/togl_fm/viewer", "out/togl_fm_sym/viewer",
                "out/togl/filtrations", "out/togl_fm/filtrations",
                "out/togl_sym/filtrations", "out/togl_fm_sym/filtrations",
                "out/togl_sym/filtrations_gfl", "out/togl_fm_sym/filtrations_gfl",
                "out/togl_sym/filtrations_gfl_h01", "out/togl_fm_sym/filtrations_gfl_h01",
            ],
            "sections": _with_renders([
                _sec("verdict", "0. Verdict", ["out/togl_sym/results.json", "out/togl_fm_sym/results.json"]),
                _sec("status", "1. Status and question", ["togl_liver_benchmark_agent_prompt.md"]),
                _sec("data", "2. Data", ["report_phase1.html", "out/togl_fm/pca.npz"]),
                _sec("methods", "3. Shared methods", ["togl_config.py", "togl_report.md"]),
                _sec("exp-4-1", "4.1 TOGL on composition", ["out/togl/results.json"],
                     maps={"folder": "out/togl/viewer", "layers": None}, superseded_by=superseded,
                     domain_metrics="out/togl_domain_metrics.csv"),
                _sec("exp-4-2", "4.2 TOGL on Virchow2", ["out/togl_fm/results.json"],
                     maps={"folder": "out/togl_fm/viewer", "layers": None}, superseded_by=superseded,
                     domain_metrics="out/togl_domain_metrics.csv"),
                _sec("exp-4-3", "4.3 Domain regulariser v1", ["out/togl/results.json", "out/togl_fm/results.json"],
                     maps={"folder": "out/togl_fm/viewer", "layers": None}, superseded_by=superseded,
                     domain_metrics="out/togl_domain_metrics.csv"),
                _sec("exp-4-4", "4.4 Domain regulariser v2", ["out/togl/results.json", "out/togl_fm/results.json"],
                     maps={"folder": "out/togl_fm/viewer", "layers": None}, superseded_by=superseded,
                     domain_metrics="out/togl_domain_metrics.csv"),
                _sec("exp-4-5", "4.5 Symmetrised-edge rerun",
                     ["out/togl_sym/results.json", "out/togl_fm_sym/results.json"],
                     maps={"folder": "out/togl_fm_sym/viewer", "layers": None},
                     domain_metrics="out/togl_domain_metrics_sym.csv"),
                _sec("exp-4-6", "4.6 GFL with H0", ["out/togl_sym/results.json", "out/togl_fm_sym/results.json"],
                     maps={"folder": "out/togl_fm_sym/viewer", "layers": None},
                     domain_metrics="out/togl_domain_metrics_sym.csv"),
                _sec("exp-4-7", "4.7 GFL with H1", ["out/togl_sym/results.json", "out/togl_fm_sym/results.json"],
                     maps={"folder": "out/togl_fm_sym/viewer", "layers": None},
                     domain_metrics="out/togl_domain_metrics_sym.csv"),
                _sec("maps", "5. Map evidence across experiments",
                     ["report/panel_phase2.csv", "out/togl/viewer", "out/togl_fm/viewer", "out/togl_fm_sym/viewer",
                      "out/report_cache", "out/togl_fm/filtration_celltypes_summary.csv",
                      "out/togl_fm_sym/filtration_celltypes_summary.csv", "out/togl_stripe_check_sym.csv",
                      "out/togl_domain_metrics_sym.csv"]),
                _sec("known-issues", "6. Known issues", ["out/togl_stripe_check.csv", "out/togl_stripe_check_sym.csv"]),
                _sec("reproduce", "A. Reproducibility", ["report/run_metadata.json", "togl_config.py"]),
            ], phase2_sections.SECTIONS),
        }
    raise ValueError(f"unknown phase {phase!r}; use phase1 or phase2")


def check_inputs(m: dict, root: Path) -> list[str]:
    """Problems with the manifest's inputs under root: a results.json missing, a model without a complete entry
    (complete_runs < repeats, or no metrics entry), a result file or an export folder missing or empty."""
    root = Path(root)
    problems = []
    for res in m["results"]:
        p = root / res["path"]
        if not p.exists():
            problems.append(f"{res['path']}: missing")
            continue
        d = json.loads(p.read_text())
        runs, metrics = d.get("complete_runs", {}), d.get("metrics", {})
        for model in res["models"]:
            n = runs.get(model, 0)
            if n < m["repeats"] or model not in metrics:
                problems.append(f"{res['path']}: model {model} incomplete "
                                f"({n}/{m['repeats']} repeats, metrics {'present' if model in metrics else 'missing'})")
    for f in m.get("result_files", []):
        if not (root / f).exists():
            problems.append(f"{f}: missing")
    for folder in m["exports"]:
        p = root / folder
        if not p.is_dir() or not any(p.iterdir()):
            problems.append(f"{folder}: export folder missing or empty")
    return problems


def _section_html(sec: dict, ctx: dict) -> str:
    body = sec["render"](ctx) if sec.get("render") else (
        f'<p class="stub">Content added in Task {9 if ctx["manifest"]["phase"] == "phase1" else 10}.</p>')
    note = ""
    if sec.get("superseded_by"):
        note = (f'<p class="note superseded">Superseded by {parts.esc(sec["superseded_by"])}: these runs used '
                f'one-way edges; their numbers and maps are kept as run and every table and figure is labelled.</p>')
    return f'<section id="{parts.esc(sec["id"])}"><h2>{parts.esc(sec["title"])}</h2>{note}{body}</section>'


def render(m: dict, ctx: dict) -> str:
    css = STYLE.read_text()
    v = m["viewer"]
    header = (f'<header><p class="eyebrow">{parts.esc(m["eyebrow"])}</p><h1>{parts.esc(m["title"])}</h1>'
              f'{parts.stamp_html(ctx["stamp"])}'
              f'<p class="note">Map links open the liver viewer at {parts.esc(v["base"])}. Start it with: '
              f'<code>{parts.esc(v["start"])}</code></p></header>')
    sections = "\n".join(_section_html(s, ctx) for s in m["sections"])
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{parts.esc(m['title'])}</title>"
            f'<link rel="stylesheet" href="{FONTS}">'
            f"<style>\n{css}</style></head>\n<body><main>\n{header}\n{sections}\n</main></body></html>\n")


def build(phase: str, root: Path = STUDY, repo: Path = REPO, out: Path | None = None) -> Path:
    m = manifest(phase)
    root = Path(root)
    problems = check_inputs(m, root)
    if problems and m["strict"]:
        raise BuildRefused(f"{phase}: refusing to build, inputs incomplete:\n  " + "\n  ".join(problems))
    for p in problems:
        print(f"WARNING: {p}")
    st = parts.stamp(repo)  # before writing, so the report being written cannot mark the tree dirty
    panel_path = root / m["panel"]
    meta_path = root / m["run_metadata"]
    ctx = {
        "root": root, "manifest": m, "stamp": st, "base": m["viewer"]["base"],
        "panel": pd.read_csv(panel_path) if panel_path.exists() else None,
        "meta": json.loads(meta_path.read_text()) if meta_path.exists() else {},
    }
    html = render(m, ctx)
    out = Path(out) if out else root / m["output"]
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(html, encoding="utf-8")
    try:
        parts.check_size(tmp)  # before replacing: an over-limit build must not overwrite the last good report
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)
    n = ctx.get("N")
    print(f"wrote {out}; stamp: commit {st['commit']}, dirty {st['dirty']}; tagged values: {n.count if n else 0}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("phase", choices=["phase1", "phase2"])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        build(a.phase, out=a.out)
    except BuildRefused as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
