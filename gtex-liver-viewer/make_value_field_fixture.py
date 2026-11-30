"""A fields folder (serve.py --fields) for one slide, to check value-encoded field layers in the browser.

Writes <out>/<slide>/fields.json with three layers and <out>/ref/<key>.json, the cohort references:
- gradient: u16rg, a left-to-right gradient with a NaN hole in the middle, its reference spanning a wider range
  than this slide, so that cohort and slide scaling differ in contrast;
- diverging: u16rg, diverging, values from about -0.3 to 0.8, so that 0 sits off the middle of the slide's range;
- legacy: a colour PNG without "encoding", as the earlier field folders hold.
Off an ellipse of "tissue" every layer is transparent.

    ../gtex-liver-chromatic-domains/.venv/bin/python make_value_field_fixture.py <slide_id> <out> [--like fields.json]

--like copies the grid's placement (origin_px, bin_px, shape, params) from a slide's existing fields.json, so that the
layers lie over its H&E; without it the grid starts at the slide's corner, 120 x 160 bins of 200 px.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gtex-liver-topo-gnn"))
import field_layers  # noqa: E402 (the study's module, on the path above)


def layers(shape: tuple[int, int]) -> dict[str, np.ndarray]:
    rows, cols = shape
    y, x = np.mgrid[0:rows, 0:cols]
    u, v = x / max(cols - 1, 1), y / max(rows - 1, 1)
    tissue = ((u - 0.5) / 0.48) ** 2 + ((v - 0.5) / 0.46) ** 2 <= 1
    gradient = u + 0.1 * np.sin(12 * v)
    gradient[((u - 0.5) / 0.12) ** 2 + ((v - 0.5) / 0.15) ** 2 <= 1] = np.nan  # the hole
    diverging = 0.25 + 0.55 * np.sin(2 * np.pi * u) * np.cos(np.pi * v)
    legacy = v.copy()
    out = {"gradient": gradient, "diverging": diverging, "legacy": legacy}
    for values in out.values():
        values[~tissue] = np.nan
    return out


def legacy_png(values: np.ndarray, lo: float, hi: float) -> bytes:
    """A colour PNG as the earlier fields were drawn (magma, transparent where there is no value)."""
    import io

    import matplotlib

    t = np.clip((np.nan_to_num(values, nan=lo) - lo) / (hi - lo), 0, 1)
    rgba = (matplotlib.colormaps["magma"](t) * 255).round().astype(np.uint8)
    rgba[np.isnan(values), 3] = 0
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, format="PNG")
    return buffer.getvalue()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("slide", help="a slide ID of the cohort the viewer shows")
    parser.add_argument("out", type=Path, help="the fields folder to write (serve.py --fields <out>)")
    parser.add_argument("--like", type=Path, help="a fields.json whose grid placement to copy")
    args = parser.parse_args(argv)
    if args.like is not None:
        like = json.loads(args.like.read_text())
        meta = {key: like[key] for key in ("origin_px", "bin_px", "shape", "params")}
    else:
        meta = {"origin_px": [0.0, 0.0], "bin_px": 200.0, "shape": [120, 160],
                "params": {"bin_um": 100.0, "sigma_um": None, "k": None}}
    meta = {"slide": args.slide, **meta, "fields": []}
    folder = args.out / args.slide
    folder.mkdir(parents=True, exist_ok=True)
    values = layers(tuple(meta["shape"]))

    png, lo, hi = field_layers.encode(values["gradient"])
    (folder / "gradient.png").write_bytes(png)
    cohort = [values["gradient"] * 2.0 - 0.5, values["gradient"]]  # a cohort spanning wider than this slide
    field_layers.write_ref(args.out, "fixture.gradient", "fixture cohort (gradient, fold 0)", 2, cohort)
    meta["fields"].append(field_layers.layer_entry(
        "gradient", "Fixture gradient (value-encoded)", "viridis", lo, hi, "fixture.gradient"))

    png, lo, hi = field_layers.encode(values["diverging"])
    (folder / "diverging.png").write_bytes(png)
    field_layers.write_ref(args.out, "fixture.diverging", "fixture cohort (diverging, fold 0)", 1,
                           [values["diverging"]])
    meta["fields"].append(field_layers.layer_entry(
        "diverging", "Fixture diverging (value-encoded)", "RdBu_r", lo, hi, "fixture.diverging", diverging=True))

    finite = values["legacy"][np.isfinite(values["legacy"])]
    lo, hi = float(finite.min()), float(finite.max())
    (folder / "legacy.png").write_bytes(legacy_png(values["legacy"], lo, hi))
    meta["fields"].append({"name": "legacy", "label": "Fixture legacy (baked colours)", "lo": lo, "hi": hi,
                           "cmap": "magma"})

    (folder / "fields.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {folder} ({', '.join(f['name'] for f in meta['fields'])}) and {args.out / 'ref'}")


if __name__ == "__main__":
    main()
