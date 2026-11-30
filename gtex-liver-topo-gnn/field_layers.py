"""Value-encoded map layers: float field <-> RGBA8 PNG (u16 split over R,G).

q = round((x - lo) / (hi - lo) * 65534); R = q >> 8, G = q & 255, B = 0, A = 255.
NaN pixels are (0, 0, 0, 0). No colour-management chunks are written so that
browsers (canvas getImageData) return the exact bytes.
"""
from __future__ import annotations

import json
import re
from io import BytesIO
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

_KEY_RE = re.compile(r"[A-Za-z0-9_.-]+")
_QMAX = 65534


def _check_key(key: str) -> None:
    if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
        raise ValueError(f"invalid key {key!r}; must match [A-Za-z0-9_.-]+")


def encode(values: np.ndarray) -> tuple[bytes, float, float]:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 2:
        raise ValueError("values must be 2-D")
    fin = np.isfinite(v)
    rgba = np.zeros(v.shape + (4,), dtype=np.uint8)
    if not fin.any():
        lo = hi = 0.0
    else:
        lo, hi = float(v[fin].min()), float(v[fin].max())
        if hi == lo:
            hi = lo + 1e-12
        q = np.rint((v[fin] - lo) / (hi - lo) * _QMAX).astype(np.int64)
        q = np.clip(q, 0, _QMAX)
        px = np.zeros((int(fin.sum()), 4), dtype=np.uint8)
        px[:, 0] = q >> 8
        px[:, 1] = q & 255
        px[:, 3] = 255
        rgba[fin] = px
    buf = BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue(), lo, hi


def decode(png: bytes, lo: float, hi: float) -> np.ndarray:
    a = np.asarray(Image.open(BytesIO(png)).convert("RGBA"))
    q = (a[..., 0].astype(np.int64) << 8) | a[..., 1].astype(np.int64)
    out = lo + q / _QMAX * (hi - lo)
    out[a[..., 3] == 0] = np.nan
    return out


def ref_percentiles(arrays: Iterable[np.ndarray]) -> list[float]:
    parts = []
    for a in arrays:
        a = np.asarray(a, dtype=np.float64).ravel()
        parts.append(a[np.isfinite(a)])
    allv = np.concatenate(parts) if parts else np.empty(0)
    if allv.size == 0:
        raise ValueError("no finite values for reference percentiles")
    return [float(x) for x in np.percentile(allv, np.arange(101))]


def write_ref(folder: Path, key: str, label: str, n_slides: int, arrays) -> None:
    _check_key(key)
    pct = ref_percentiles(arrays)
    d = Path(folder) / "ref"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{key}.json").write_text(
        json.dumps({"label": label, "n_slides": n_slides, "percentiles": pct}))


def layer_entry(name, label, cmap, lo, hi, ref_key, diverging=False) -> dict:
    _check_key(ref_key)
    return {"name": name, "label": label, "cmap": cmap, "encoding": "u16rg",
            "lo": lo, "hi": hi, "ref": ref_key, "diverging": diverging}


def scale_range(values, mode, ref_pct, p_from, p_to, diverging) -> tuple[float, float]:
    """Python twin of scaling.js."""
    if mode == "cohort":
        a, b = float(ref_pct[int(p_from)]), float(ref_pct[int(p_to)])
    elif mode == "slide":
        v = np.asarray(values, dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return 0.0, 1.0
        a, b = (float(x) for x in np.percentile(v, [p_from, p_to]))
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if diverging:
        m = max(abs(a), abs(b))
        return -m, m
    return a, b
