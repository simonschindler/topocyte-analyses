"""Values of the report read from the study's files by a source string, so every number in a report names where it
came from (data-src) and the test can check it against that file.

Source strings, `<path relative to the study folder>#<key>`:
- JSON: a dotted key, list indices as integers. A key that itself contains dots (results.json uses stage keys such
  as "0.0") is matched greedily: `test6.n_per_stage.0.0` finds n_per_stage["0.0"].
- Python module (a config): a module-level constant, `phase1_config.py#SIGMA_UM`, or an element of a tuple
  constant, `phase1_config.py#SENSITIVITY_BIN_UM.0`. The file is parsed, not imported;
  the right-hand side may be simple arithmetic (`2 / 3`).
- CSV: `count()` (rows), `count(col=value, col2=*, colA==colB)` (rows where col equals value as text, col2 is not
  empty, colA equals colB), `sum(col)`, `min(col)`, `max(col)`.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pandas as pd

from report import parts

_CSV_RE = re.compile(r"^(count|sum|min|max)\((.*)\)$")


def _json_key(v, keys: list[str]):
    if not keys:
        return v
    for n in range(len(keys), 0, -1):  # greedy: the longest dotted prefix that is a key
        k = ".".join(keys[:n])
        if isinstance(v, dict) and k in v:
            r = _json_key(v[k], keys[n:])
            if r is not None:
                return r
        elif isinstance(v, list) and n == 1:
            try:
                return _json_key(v[int(k)], keys[1:])
            except (ValueError, IndexError):
                return None
    return None


def _py_const(path: Path, name: str):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return eval(compile(ast.Expression(node.value), str(path), "eval"), {"__builtins__": {}})
    return None


def _csv(path: Path, key: str):
    m = _CSV_RE.match(key.strip())
    if not m:
        raise ValueError(f"bad CSV source key {key!r}")
    op, arg = m.groups()
    df = pd.read_csv(path, dtype=str)
    if op == "count":
        mask = pd.Series(True, index=df.index)
        for cond in filter(None, (c.strip() for c in arg.split(","))):  # values may hold spaces ("adjacent age")
            if "==" in cond:
                a, b = (x.strip() for x in cond.split("=="))
                mask &= df[a] == df[b]
            else:
                col, val = (x.strip() for x in cond.split("=", 1))
                mask &= df[col].notna() if val == "*" else (df[col] == val)
        return int(mask.sum())
    x = pd.to_numeric(df[arg.strip()])
    v = getattr(x, op)()
    return float(v) if op != "sum" or not float(v).is_integer() else int(v)


def resolve(root: Path, src: str):
    """The value named by src under root; None if the file or key is missing."""
    rel, _, key = src.partition("#")
    p = Path(root) / rel
    if not p.exists():
        return None
    if p.suffix == ".json":
        return _json_key(json.loads(p.read_text()), key.split(".") if key else [])
    if p.suffix == ".py":
        name, *idx = key.split(".")
        v = _py_const(p, name)
        for i in idx:  # a tuple constant's element: SENSITIVITY_BIN_UM.0
            v = v[int(i)] if isinstance(v, (tuple, list)) and int(i) < len(v) else None
        return v
    if p.suffix == ".csv":
        return _csv(p, key)
    raise ValueError(f"unsupported source file {rel}")


class Numbers:
    """N(src, fmt) -> the tagged number (parts.num) of the value at src; chip(src) -> a pass/fail chip tagged with
    the boolean at src. Each call reads the file again (small files; keeps the code obviously source-driven)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.count = 0

    def value(self, src: str):
        return resolve(self.root, src)

    def __call__(self, src: str, fmt: str = "{:.3f}") -> str:
        self.count += 1
        return parts.num(self.value(src), src, fmt)

    def chip(self, src: str, true="pass", false="fail") -> str:
        v = self.value(src)
        self.count += 1
        if v is None:
            return f'<span class="chip na" data-src="{parts.esc(src)}">{parts.NOT_RECORDED}</span>'
        cls, text = ("pass", true) if v else ("fail", false)
        return (f'<span class="chip {cls}" data-src="{parts.esc(src)}" data-value="{parts.esc(repr(bool(v)))}">'
                f'{parts.esc(text)}</span>')

    def svg_text(self, src: str, fmt: str, x, y, cls="val", anchor="start") -> str:
        v = self.value(src)
        self.count += 1
        if v is None:
            return (f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}" data-src="{parts.esc(src)}">'
                    f'{parts.NOT_RECORDED}</text>')
        return (f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}" data-src="{parts.esc(src)}" '
                f'data-value="{parts.esc(repr(v))}">{parts.esc(fmt.format(v))}</text>')
