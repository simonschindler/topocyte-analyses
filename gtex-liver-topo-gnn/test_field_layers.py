import json
import struct

import numpy as np
import pytest

import field_layers as fl


def _chunk_types(png):
    pos, out = 8, []
    while pos < len(png):
        n = struct.unpack(">I", png[pos:pos + 4])[0]
        out.append(png[pos + 4:pos + 8].decode())
        pos += 12 + n
    return out


def test_roundtrip_error_below_one_step():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(40, 50)) * 3
    v[rng.random(v.shape) < 0.2] = np.nan
    png, lo, hi = fl.encode(v)
    d = fl.decode(png, lo, hi)
    fin = np.isfinite(v)
    assert np.array_equal(np.isnan(d), ~fin)
    assert np.all(np.abs(d[fin] - v[fin]) <= (hi - lo) / 65534 + 1e-12)


def test_all_nan_layer_roundtrips_as_nodata():
    v = np.full((4, 5), np.nan)
    png, lo, hi = fl.encode(v)
    assert (lo, hi) == (0.0, 0.0)
    assert np.isnan(fl.decode(png, lo, hi)).all()


def test_constant_layer_encodes_without_nan():
    v = np.full((3, 3), 2.5)
    png, lo, hi = fl.encode(v)
    assert hi == lo + 1e-12
    d = fl.decode(png, lo, hi)
    assert np.isfinite(d).all() and np.allclose(d, 2.5)


def test_png_has_no_colour_chunks():
    png, _, _ = fl.encode(np.random.default_rng(1).random((8, 8)))
    assert not set(_chunk_types(png)) & {"gAMA", "iCCP", "sRGB", "cHRM"}


def test_png_byte_layout():
    v = np.array([[0.0, 1.0, np.nan]])
    png, lo, hi = fl.encode(v)
    from io import BytesIO
    from PIL import Image
    a = np.asarray(Image.open(BytesIO(png)))
    assert a.shape == (1, 3, 4)
    assert tuple(a[0, 0]) == (0, 0, 0, 255)
    q = 65534
    assert tuple(a[0, 1]) == (q >> 8, q & 255, 0, 255)
    assert tuple(a[0, 2]) == (0, 0, 0, 0)


def test_ref_percentiles_has_101_monotone_values():
    arrs = [np.random.default_rng(2).random((5, 5)), np.array([[np.nan, 1.0]])]
    p = fl.ref_percentiles(arrs)
    assert len(p) == 101 and all(b >= a for a, b in zip(p, p[1:]))


def test_ref_percentiles_no_finite_raises():
    with pytest.raises(ValueError):
        fl.ref_percentiles([np.full((2, 2), np.nan)])


def test_write_ref_and_key_validation(tmp_path):
    fl.write_ref(tmp_path, "si_share__cohort", "SI", 3, [np.arange(10.0)])
    d = json.loads((tmp_path / "ref" / "si_share__cohort.json").read_text())
    assert d["label"] == "SI" and d["n_slides"] == 3 and len(d["percentiles"]) == 101
    with pytest.raises(ValueError):
        fl.write_ref(tmp_path, "../x", "l", 1, [np.arange(3.0)])


def test_layer_entry():
    e = fl.layer_entry("n", "L", "viridis", 0.0, 1.0, "a__b")
    assert e == {"name": "n", "label": "L", "cmap": "viridis", "encoding": "u16rg",
                 "lo": 0.0, "hi": 1.0, "ref": "a__b", "diverging": False}
    with pytest.raises(ValueError):
        fl.layer_entry("n", "L", "viridis", 0.0, 1.0, "bad key")


def test_diverging_scaling_is_symmetric():
    v = np.array([-1.0, 2.0, 5.0, 10.0])
    lo, hi = fl.scale_range(v, "slide", None, 0, 100, True)
    assert lo == -hi and hi == 10.0


def test_cohort_scaling_reads_ref():
    pct = list(np.linspace(0, 1, 101) ** 2)
    assert fl.scale_range(np.zeros(3), "cohort", pct, 2, 98, False) == (pct[2], pct[98])


def test_slide_scaling_no_finite():
    assert fl.scale_range(np.full(3, np.nan), "slide", None, 2, 98, False) == (0.0, 1.0)
