"""Parts of the generated reports (report/build_report.py): build stamp, tables, forest plots, map pairs, reproduce
blocks, size check. Every part returns an HTML string; nothing here reads the network or W&B.

Maps are read from the viewer's u16rg layer PNGs (field_layers.decode), so a report figure shows exactly the values
the viewer shows for the same slide, layer and scaling.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import subprocess
from datetime import datetime
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode, urlparse

import numpy as np
import pandas as pd
from matplotlib import colormaps
from PIL import Image

import field_layers

NOT_RECORDED = "not recorded"
PHASE2_BASE = "http://127.0.0.1:8766/"
# Folders whose state the stamp vouches for, and outputs inside them that are not code (the reports themselves).
STAMPED = ("gtex-liver-topo-gnn", "gtex-liver-viewer")
NOT_CODE = (":(exclude,glob)gtex-liver-topo-gnn/report_phase*.html",
            ":(exclude,glob)gtex-liver-topo-gnn/report_phase*.html.tmp",
            ":(exclude,glob)gtex-liver-topo-gnn/report_mae.html",
            ":(exclude,glob)gtex-liver-topo-gnn/report_mae.html.tmp")


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def _missing(v) -> bool:
    """None, NaN of any float type, pd.NA / NaT, infinities, and empty strings or containers."""
    if isinstance(v, (str, list, tuple, dict, set)):
        return len(v) == 0
    if v is None or (np.ndim(v) == 0 and pd.isna(v)):
        return True
    if isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return True
    return False


def missing_html() -> str:
    return f'<span class="missing">{NOT_RECORDED}</span>'


# --- build stamp -------------------------------------------------------------------------------------------------

def stamp(repo: Path) -> dict:
    """{"commit": HEAD hash or None, "dirty": bool, "built": ISO timestamp, "dirty_files": [...]}.

    dirty = `git status --porcelain -- gtex-liver-topo-gnn gtex-liver-viewer` has lines. Porcelain already omits
    ignored files (out/, logs/, ...) and lists untracked, non-ignored ones. The report files themselves are excluded:
    they are outputs, and a rebuilt report must not mark the next build dirty. If git fails, commit is None and the
    tree counts as dirty (nothing can be vouched for).
    """
    repo = Path(repo)
    built = datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", *STAMPED, *NOT_CODE],
                                capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": True, "built": built, "dirty_files": []}
    lines = [ln for ln in status.splitlines() if ln.strip()]
    return {"commit": commit, "dirty": bool(lines), "built": built, "dirty_files": [ln[3:] for ln in lines]}


def stamp_html(s: dict) -> str:
    commit = s.get("commit")
    if _missing(commit):
        what = f"commit {NOT_RECORDED} (not a git checkout); treat as an uncommitted working tree"
    elif s.get("dirty"):
        n = len(s.get("dirty_files") or [])
        what = (f"uncommitted working tree (based on commit {esc(commit[:12])}; {n} changed or untracked file"
                f"{'' if n == 1 else 's'} in the study or viewer)")
    else:
        what = f"commit {esc(commit)}"
    cls = "stamp dirty" if (s.get("dirty") or _missing(commit)) else "stamp"
    return f'<p class="{cls}">Built {esc(s.get("built") or NOT_RECORDED)} from {what}</p>'


# --- numbers with their source ------------------------------------------------------------------------------------

def lookup(root: Path, src: str):
    """The value at `src` = "<path relative to root>#<dotted key>" (list indices as integers), e.g.
    "out/togl_fm_sym/results.json#paired.togl_minus_control.ci.0". None if the file or key is missing."""
    rel, _, key = src.partition("#")
    p = Path(root) / rel
    if not p.exists():
        return None
    v = json.loads(p.read_text())
    for k in key.split(".") if key else []:
        if isinstance(v, list):
            try:
                v = v[int(k)]
            except (ValueError, IndexError):
                return None
        elif isinstance(v, dict) and k in v:
            v = v[k]
        else:
            return None
    return v


def num(value, src: str, fmt: str = "{:.3f}") -> str:
    """A number tagged with its source (data-src, as for lookup) and full value (data-value), for the report tests."""
    if _missing(value):
        return f'<span class="num missing" data-src="{esc(src)}">{NOT_RECORDED}</span>'
    return (f'<span class="num" data-src="{esc(src)}" data-value="{esc(repr(value))}">'
            f'{esc(fmt.format(value))}</span>')


# --- tables -------------------------------------------------------------------------------------------------------

def table(df, caption, fmt=None) -> str:
    """HTML table of a DataFrame. fmt: None, one format string for every numeric column, or {column: format string
    or callable}. Numeric cells get class "num"; NaN / None render as "not recorded"."""
    fmt = fmt or {}
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            is_num = isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            f = fmt.get(c) if isinstance(fmt, dict) else (fmt if is_num else None)
            if _missing(v) or (is_num and not np.isfinite(float(v))):
                cells.append(f'<td>{missing_html()}</td>')
                continue
            text = f(v) if callable(f) else (f.format(v) if f else str(v))
            cells.append(f'<td class="num">{esc(text)}</td>' if is_num else f"<td>{esc(text)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div class="table-box"><table><caption>{esc(caption)}</caption>'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


# --- forest plot --------------------------------------------------------------------------------------------------

def forest_svg(rows, title) -> str:
    """Inline SVG: one row per comparison (point = delta, line = [lo, hi]) and one vertical line at 0.
    rows: list of {"label", "delta", "lo", "hi"}; a row without lo/hi shows its point only."""
    label_w, plot_w, right_w, row_h, top, bottom = 230, 360, 150, 26, 34, 30
    width = label_w + plot_w + right_w
    height = top + row_h * max(len(rows), 1) + bottom
    vals = [0.0]
    for r in rows:
        vals += [float(r[k]) for k in ("delta", "lo", "hi") if not _missing(r.get(k))]
    a, b = min(vals), max(vals)
    pad = (b - a) * 0.08 or 0.01
    a, b = a - pad, b + pad

    def x(v):
        return label_w + (float(v) - a) / (b - a) * plot_w

    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}" '
           f'xmlns="http://www.w3.org/2000/svg">', f'<text x="0" y="16">{esc(title)}</text>']
    y_end = top + row_h * len(rows)
    out.append(f'<line class="zero" x1="{x(0):.1f}" y1="{top - 6}" x2="{x(0):.1f}" y2="{y_end:.1f}"/>')
    for i, r in enumerate(rows):
        y = top + row_h * i + row_h / 2
        has_ci = not (_missing(r.get("lo")) or _missing(r.get("hi")))
        parts_ = [f'<g class="row"><text x="0" y="{y + 4:.1f}">{esc(r["label"])}</text>']
        if has_ci:
            parts_.append(f'<line class="ci" x1="{x(r["lo"]):.1f}" y1="{y:.1f}" x2="{x(r["hi"]):.1f}" '
                          f'y2="{y:.1f}"/>')
        if not _missing(r.get("delta")):
            parts_.append(f'<circle class="point" cx="{x(r["delta"]):.1f}" cy="{y:.1f}" r="4"/>')
            ci = f' [{float(r["lo"]):+.3f}, {float(r["hi"]):+.3f}]' if has_ci else f" (CI {NOT_RECORDED})"
            txt = f'{float(r["delta"]):+.3f}{ci}'
        else:
            txt = NOT_RECORDED
        parts_.append(f'<text class="val" x="{label_w + plot_w + 8}" y="{y + 4:.1f}">{esc(txt)}</text></g>')
        out.append("".join(parts_))
    for v in (a + pad, 0.0, b - pad):
        out.append(f'<text class="tick" x="{x(v):.1f}" y="{y_end + 18:.1f}" text-anchor="middle">{v:+.2f}</text>')
    out.append("</svg>")
    return "\n".join(out)


# --- maps ---------------------------------------------------------------------------------------------------------

def _cmap_name(entry: dict) -> str:
    """As defaultCmap in the viewer's scaling.js: RdBu_r for a diverging layer, else its own (viridis if unknown)."""
    if entry.get("diverging"):
        return "RdBu_r"
    name = entry.get("cmap") or "viridis"
    return name if name in colormaps else "viridis"


def _downsample(values2d, width_px):
    """Nearest-neighbour downsampling to width_px columns (aspect kept); no averaging, so NaN never spreads."""
    v = np.asarray(values2d, dtype=np.float64)
    h, w = v.shape
    if width_px >= w:
        return v
    out_h = max(1, round(h * width_px / w))
    ri = np.minimum(((np.arange(out_h) + 0.5) * h / out_h).astype(int), h - 1)
    ci = np.minimum(((np.arange(width_px) + 0.5) * w / width_px).astype(int), w - 1)
    return v[np.ix_(ri, ci)]


def map_png(values2d, lo, hi, cmap, width_px, alt="") -> str:
    """An <img> with a base64 PNG data URI: values coloured by the matplotlib colour map `cmap` over [lo, hi]
    (clipped), NaN transparent. Downsampled to width_px (nearest neighbour) before colouring; a narrower raster is
    kept as it is and shown at width_px with pixelated scaling."""
    v = _downsample(values2d, int(width_px))
    fin = np.isfinite(v)
    t = np.full(v.shape, 0.5) if hi == lo else (v - lo) / (hi - lo)
    t = np.clip(np.where(fin, t, 0.0), 0.0, 1.0)
    rgba = (colormaps[cmap](t) * 255).round().astype(np.uint8)
    rgba[~fin] = 0
    buf = BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    h, w = v.shape
    disp_w = int(width_px)
    disp_h = max(1, round(h * disp_w / w))
    return (f'<img class="map" width="{disp_w}" height="{disp_h}" alt="{esc(alt)}" '
            f'src="data:image/png;base64,{data}">')


def viewer_link(slide, layer, scale, base=PHASE2_BASE, p_from=2, p_to=98) -> str:
    """The viewer address that restores slide, field layer and its scaling (app.js reads slide, layer, scale, from,
    to)."""
    if scale not in ("cohort", "slide"):
        raise ValueError(f"scale must be 'cohort' or 'slide', not {scale!r}")
    q = urlencode({"slide": slide, "layer": layer, "scale": scale, "from": p_from, "to": p_to})
    return f"{base}?{q}"


def load_ref(viewer_dir: Path, key: str):
    """The cohort reference sidecar <viewer>/ref/<key>.json, or None if there is none (a layer with no finite values
    across its reference set has no sidecar)."""
    p = Path(viewer_dir) / "ref" / f"{key}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _fmt(v) -> str:
    return f"{v:.4g}"


def map_pair(layer_png_path, entry, width_px, *, slide=None, stage=None, fold=None, base=PHASE2_BASE,
             p_from=2, p_to=98, viewer_run=None, viewer_start=None) -> str:
    """Cohort-scaled and slide-scaled images of one viewer layer side by side, with a caption naming slide, stage,
    fold model, layer, reference and ranges, and viewer links for both scalings.

    layer_png_path: <viewer>/<slide>/<name>.png (u16rg); entry: its fields.json entry. The cohort reference is the
    sidecar <viewer>/ref/<entry["ref"]>.json of the same viewer folder (load_ref), so a layer cannot be paired with
    another fold's reference; with no "ref" key or no sidecar, slide scaling only, said in the caption. slide
    defaults to the PNG's folder name. fold: the fold model (None for a fixed field, shown as "fixed field").
    viewer_run / viewer_start: the run whose viewer the links need and the command that starts it; the link text
    names the run and the caption the command, since a viewer started on another run serves a layer of the same name
    from that run (or none).
    """
    path = Path(layer_png_path)
    ref = load_ref(path.parent.parent, entry["ref"]) if entry.get("ref") else None
    slide = slide or path.parent.name
    values = field_layers.decode(path.read_bytes(), float(entry["lo"]), float(entry["hi"]))
    cmap = _cmap_name(entry)
    div = bool(entry.get("diverging"))
    s_lo, s_hi = field_layers.scale_range(values, "slide", None, p_from, p_to, div)
    name = entry["name"]
    link_text = f"view in viewer ({esc(viewer_run)})" if viewer_run else "view in viewer"
    blocks, ranges = [], []
    if ref is not None:
        c_lo, c_hi = field_layers.scale_range(values, "cohort", ref["percentiles"], p_from, p_to, div)
        blocks.append(
            f'<div><span class="scale-label">cohort scaling</span>'
            f'{map_png(values, c_lo, c_hi, cmap, width_px, alt=f"{slide} {name} cohort scaling")}'
            f'<a href="{esc(viewer_link(slide, name, "cohort", base, p_from, p_to))}">{link_text}</a></div>')
        ranges.append(f"cohort scaling, reference “{esc(ref.get('label') or NOT_RECORDED)}”: percentiles "
                      f"{p_from}–{p_to} = {_fmt(c_lo)} to {_fmt(c_hi)}")
    else:
        blocks.append('<div class="no-ref">no cohort reference (no finite values across the reference set); '
                      'slide scaling only</div>')
        ranges.append("cohort scaling: no cohort reference for this layer")
    blocks.append(
        f'<div><span class="scale-label">slide scaling</span>'
        f'{map_png(values, s_lo, s_hi, cmap, width_px, alt=f"{slide} {name} slide scaling")}'
        f'<a href="{esc(viewer_link(slide, name, "slide", base, p_from, p_to))}">{link_text}</a></div>')
    ranges.append(f"slide scaling: percentiles {p_from}–{p_to} of this slide = {_fmt(s_lo)} to {_fmt(s_hi)}")
    stage_txt = f"stage {esc(stage)}" if not _missing(stage) else f"stage {NOT_RECORDED}"
    fold_txt = f"fold {esc(fold)} model" if not _missing(fold) else "fixed field"
    sym = " (symmetric around 0)" if div else ""
    caption = (f"{esc(slide)}, {stage_txt}, {fold_txt}. Layer {esc(entry.get('label') or name)} "
               f"(<code>{esc(name)}</code>, {esc(cmap)}{sym}). " + "; ".join(ranges) + ".")
    if viewer_start:
        port = urlparse(base).port
        caption += (f" Viewer links: run {esc(viewer_run) + ', ' if viewer_run else ''}started with "
                    f"<code>{esc(viewer_start)}</code>{f' (port {port})' if port else ''}.")
    return (f'<figure class="map-figure"><div class="map-pair">{"".join(blocks)}</div>'
            f"<figcaption>{caption}</figcaption></figure>")


# --- reproduce block ----------------------------------------------------------------------------------------------

# (key, label) in display order; every one is shown, as "not recorded" when missing.
REPRO_FIELDS = [
    ("commit", "Commit"),
    ("settings", "Settings"),
    ("commands", "Commands"),
    ("seeds", "Seeds"),
    ("splits_sha256", "SHA-256 of splits.csv"),
    ("label_sha256", "SHA-256 of label files"),
    ("job_ids", "Job IDs"),
    ("hardware", "Hardware"),
    ("hours", "Compute hours"),
    ("wandb_group", "W&B group"),
    ("outputs", "Output paths"),
]


def _value_html(v) -> str:
    if _missing(v):
        return missing_html()
    if isinstance(v, dict):
        items = "".join(f"<li><code>{esc(k)}</code>: {_value_html(x)}</li>" for k, x in v.items())
        return f"<ul>{items}</ul>"
    if isinstance(v, (list, tuple)):
        if all(isinstance(x, (int, np.integer)) for x in v):
            return f'<span class="num">{esc(", ".join(str(x) for x in v))}</span>'
        return "<pre>" + "\n".join(esc(x) if not _missing(x) else NOT_RECORDED for x in v) + "</pre>"
    if isinstance(v, (float, np.floating)):
        return f'<span class="num">{float(v):.4g}</span>'
    return f"<code>{esc(v)}</code>"


def reproduce_block(entries: dict) -> str:
    """Definition list of everything needed to rerun one experiment (REPRO_FIELDS, then any extra keys). Missing,
    None, NaN or empty values, also inside settings, render as "not recorded"."""
    keys = [k for k, _ in REPRO_FIELDS] + [k for k in entries if k not in dict(REPRO_FIELDS)]
    labels = dict(REPRO_FIELDS)
    items = "".join(f"<dt>{esc(labels.get(k, k))}</dt><dd>{_value_html(entries.get(k))}</dd>" for k in keys)
    return f'<dl class="repro">{items}</dl>'


def file_sha256(path: Path):
    """SHA-256 hex digest of a file, None if it does not exist."""
    p = Path(path)
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_metadata(meta: dict, prefix: str) -> dict:
    """job_ids, hardware and hours of the run_metadata.json runs whose key starts with prefix (e.g.
    "togl-fm-sym/togl/"). Hours sum only known seconds; if any run lacks them the value says how many."""
    runs = {k: v for k, v in meta.items() if k.startswith(prefix) and not k.startswith("_")}
    if not runs:
        return {"job_ids": None, "hardware": None, "hours": None}
    jobs = sorted({str(v["job_id"]) for v in runs.values() if not _missing(v.get("job_id"))})
    hw: dict = {}
    for v in runs.values():
        h = v.get("hardware") or NOT_RECORDED
        hw[h] = hw.get(h, 0) + 1
    secs = [v.get("seconds") for v in runs.values()]
    known = [s for s in secs if not _missing(s)]
    n_miss = len(secs) - len(known)
    if not known:
        hours = None
    else:
        hours = f"{sum(known) / 3600:.2f} h over {len(known)} run{'' if len(known) == 1 else 's'}" + (
            f" ({n_miss} run{'' if n_miss == 1 else 's'} {NOT_RECORDED})" if n_miss else "")
    return {"job_ids": jobs or None,
            "hardware": ", ".join(f"{k}: {n} run{'' if n == 1 else 's'}" for k, n in hw.items()),
            "hours": hours}


# --- size check ---------------------------------------------------------------------------------------------------

_SECTION_RE = re.compile(rb'<section\b[^>]*\bid="([^"]+)"')


def check_size(path, budget_mb=25, fail_mb=45) -> None:
    """Print the size of each <section id=...> (and of the rest) and the total; warn above budget_mb, raise
    RuntimeError above fail_mb."""
    text = Path(path).read_bytes()
    total = len(text)
    # offsets in bytes, so multi-byte characters do not shift the split
    starts = [(m.start(), m.group(1).decode()) for m in _SECTION_RE.finditer(text)]
    sizes = []
    for i, (s, name) in enumerate(starts):
        e = starts[i + 1][0] if i + 1 < len(starts) else text.rfind(b"</main>")
        if e < s:
            e = total
        sizes.append((name, e - s))
    rest = total - sum(n for _, n in sizes)
    mb = 1024 * 1024
    for name, n in sizes:
        print(f"  {name:<32} {n / mb:8.2f} MB")
    print(f"  {'(header, style, rest)':<32} {rest / mb:8.2f} MB")
    print(f"  {'total':<32} {total / mb:8.2f} MB  (budget {budget_mb} MB, fails above {fail_mb} MB)")
    if total > fail_mb * mb:
        raise RuntimeError(f"{path}: {total / mb:.1f} MB is above the {fail_mb} MB limit")
    if total > budget_mb * mb:
        print(f"WARNING: {path} is above the {budget_mb} MB budget")
