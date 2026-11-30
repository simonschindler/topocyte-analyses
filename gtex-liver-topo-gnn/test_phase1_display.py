import json

import numpy as np
import pandas as pd
import pytest

import field_layers as fl
import persistence_compare as pc
import phase1_display as pd1
import phase1_stats as ps
import scar_fields as sf


def nested_rings(size=80, outer=1.0, inner=2.0):
    """An outer square ring holding an inner square ring on a 0.2 background, framed by NaN."""
    f = np.full((size, size), 0.2) + 0.001 * np.random.default_rng(0).standard_normal((size, size))

    def ring(lo, hi, v, w=2):
        f[lo:hi, lo:lo + w] = f[lo:hi, hi - w:hi] = v
        f[lo:lo + w, lo:hi] = f[hi - w:hi, lo:hi] = v

    ring(10, size - 10, outer)
    ring(28, size - 28, inner)
    f[:3], f[-3:], f[:, :3], f[:, -3:] = np.nan, np.nan, np.nan, np.nan
    return f


def test_region_layer_holds_max_enclosing_persistence():
    # inner ring higher: its class (1.8) holds the centre, the outer one's (0.8) only the moat between the rings
    f = nested_rings()
    h1 = pc.grid_h1(f, sf.Grid((0.0, 0.0), 1.0, f.shape))
    layer = pd1.region_persistence(f, h1)
    big = h1[~h1["capped"]].sort_values("persistence", ascending=False)
    inner, outer = big["persistence"].iloc[0], big["persistence"].iloc[1]
    assert inner > outer > 0.5
    c = f.shape[0] // 2
    assert layer[c, c] == pytest.approx(inner)
    assert layer[20, c] == pytest.approx(outer)  # the moat between the rings: the outer class only
    assert np.isnan(layer[1, 1])  # outside the tissue
    assert np.isnan(layer[11, c])  # on the outer ring itself: in no region


def test_region_layer_takes_the_max_where_regions_nest():
    # outer ring higher: its region (below 2.0, holding its death bin on the inner ring) is the whole interior, so the
    # centre lies in both regions and gets the larger persistence, the outer class's (2.0 - 1.0 > 1.0 - 0.2)
    f = nested_rings(outer=2.0, inner=1.0)
    h1 = pc.grid_h1(f, sf.Grid((0.0, 0.0), 1.0, f.shape))
    layer = pd1.region_persistence(f, h1)
    big = h1[~h1["capped"]].sort_values("persistence", ascending=False)
    first, second = big["persistence"].iloc[0], big["persistence"].iloc[1]
    assert first > second > 0.5
    c = f.shape[0] // 2
    assert layer[c, c] == pytest.approx(first)
    assert layer[20, c] == pytest.approx(first)
    assert layer[29, c] == pytest.approx(first)  # the inner ring is inside the outer region


def test_region_layer_ignores_capped_classes():
    f = nested_rings()
    f[30:50, 30:50] = np.nan  # a hole inside the inner ring: its class is capped
    h1 = pc.grid_h1(f, sf.Grid((0.0, 0.0), 1.0, f.shape))
    assert h1["capped"].any()
    layer = pd1.region_persistence(f, h1)
    fin = h1.loc[~h1["capped"], "persistence"]
    v = layer[np.isfinite(layer)]
    assert set(np.unique(v)) <= set(fin.to_numpy())


def test_check_compares_classes_by_position_and_birth():
    stored = pd.DataFrame({"birth": [0.5, 0.9], "death": [0.1, 0.2], "persistence": [0.4, 0.7], "row": [1, 3],
                           "col": [2, 4], "capped": [False, False]})
    same = stored.iloc[::-1].reset_index(drop=True)
    assert pd1.compare_classes(stored, same) == (2, 2, 0.0)
    off = same.assign(persistence=same["persistence"] + [1e-3, 0])
    assert pd1.compare_classes(stored, off)[2] == pytest.approx(1e-3, abs=1e-7)  # compared at float32
    n_s, n_r, d = pd1.compare_classes(stored, same.iloc[:1])
    assert (n_s, n_r) == (2, 1) and np.isnan(d)


def test_write_slide_layers_round_trip(tmp_path):
    f = nested_rings()
    grid = sf.Grid((100.0, 200.0), 101.2, f.shape)
    h1 = pc.grid_h1(f, grid)
    meta = pd1.write_slide(tmp_path, "S1", f, h1, grid, {"bin_um": 50.0})
    m = json.loads((tmp_path / "S1" / "fields.json").read_text())
    assert m == json.loads(json.dumps(meta))
    assert m["origin_px"] == [100.0, 200.0] and m["bin_px"] == 101.2 and m["shape"] == list(f.shape)
    names = {e["name"]: e for e in m["fields"]}
    assert names["stromal_immune_frac"]["ref"] == "stromal_immune_frac__cohort"
    assert names["h1_region_pers"]["ref"] == "h1_region_pers__cohort"
    for e in m["fields"]:
        assert e["encoding"] == "u16rg"
    back = fl.decode((tmp_path / "S1" / "stromal_immune_frac.png").read_bytes(), names["stromal_immune_frac"]["lo"],
                     names["stromal_immune_frac"]["hi"])
    assert np.array_equal(np.isnan(back), np.isnan(f))
    assert np.nanmax(np.abs(back - f)) < 1e-4


def test_refs_from_written_slides(tmp_path):
    f = nested_rings()
    grid = sf.Grid((0.0, 0.0), 1.0, f.shape)
    h1 = pc.grid_h1(f, grid)
    for s in ("A", "B"):
        pd1.write_slide(tmp_path, s, f, h1, grid, {})
    n = pd1.write_refs(tmp_path, ["A", "B"])
    assert n == 2
    ref = json.loads((tmp_path / "ref" / "h1_region_pers__cohort.json").read_text())
    assert ref["label"] == "cohort: 2 Phase 1 slides" and ref["n_slides"] == 2 and len(ref["percentiles"]) == 101


@pytest.fixture(scope="module")
def real_slide():
    """The smallest slide (by cells) with stored Phase 1 classes, read from the cohort; skipped off the cluster."""
    import phase1_run as pr
    from run_scar_fields import LIVER
    classes = pr.OUT / "classes"
    if not (LIVER / "gtex_liver_cells.h5ad").is_file() or not classes.is_dir():
        pytest.skip("cohort data or Phase 1 classes absent")
    rows, f, types = pr.cohort()
    have = sorted(p.name[: -len(".csv.gz")] for p in classes.glob("*.csv.gz"))
    n = (rows.loc[have, "row_end"] - rows.loc[have, "row_start"]).sort_values()
    slide = n.index[0]
    yield slide, rows, f, types
    f.close()


def test_recompute_matches_stored_classes(real_slide, tmp_path):
    import phase1_run as pr
    slide, rows, f, types = real_slide
    row = pd1.display_slide(slide, rows, f, types, tmp_path)
    assert row["n_classes_stored"] == row["n_classes_recomputed"]
    assert row["max_abs_persistence_diff"] < 1e-9
    stored = pd.read_csv(pr.OUT / "classes" / f"{slide}.csv.gz")
    m = json.loads((tmp_path / slide / "fields.json").read_text())
    assert m["shape"][0] > 0 and len(m["fields"]) == 2
    assert len(stored) == row["n_classes_stored"]


def test_check_reads_stored_float32_text_at_float32():
    p = np.array([0.040607423, 0.3], dtype=np.float32)
    rec = pd.DataFrame({"birth": np.float32([0.5, 0.9]), "persistence": p, "row": [1, 3], "col": [2, 4]})
    stored = pd.read_csv(__import__("io").StringIO(rec.to_csv(index=False)))  # float32 repr read back as float64
    assert stored["persistence"].dtype == np.float64
    assert pd1.compare_classes(stored, rec) == (2, 2, 0.0)


def test_check_compares_birth_at_float32():
    rec = pd.DataFrame({"birth": np.float32([0.5, 0.9]), "persistence": np.float32([0.4, 0.7]), "row": [1, 3],
                        "col": [2, 4]})
    shifted = rec.assign(birth=rec["birth"] + np.float32(0.01))  # birth and death shifted alike: same persistence
    n_s, n_r, d = pd1.compare_classes(shifted, rec)
    assert (n_s, n_r) == (2, 2) and np.isnan(d)


CHECK_COLS = ["slide", "n_classes_stored", "n_classes_recomputed", "max_abs_persistence_diff", "error"]


def _write_check(path, slides):
    pd.DataFrame({"slide": slides, "n_classes_stored": 1, "n_classes_recomputed": 1, "max_abs_persistence_diff": 0.0,
                  "error": ""}).to_csv(path, index=False)


def test_merge_checks_complete(tmp_path):
    _write_check(tmp_path / "check_000.csv", ["A", "C"])
    _write_check(tmp_path / "check_001.csv", ["B"])
    check = pd1.merge_checks(tmp_path, ["A", "B", "C"])
    assert list(check["slide"]) == ["A", "B", "C"]


def test_merge_checks_refuses_a_missing_slide(tmp_path):
    _write_check(tmp_path / "check_000.csv", ["A", "C"])
    with pytest.raises(SystemExit, match="missing.*B"):
        pd1.merge_checks(tmp_path, ["A", "B", "C"])


def test_merge_checks_refuses_duplicates(tmp_path):
    _write_check(tmp_path / "check_000.csv", ["A", "B"])
    _write_check(tmp_path / "check_007.csv", ["B", "C"])  # a stale file of a run with another NTASK
    with pytest.raises(SystemExit, match="duplicate.*B"):
        pd1.merge_checks(tmp_path, ["A", "B", "C"])


def test_check_rows_records_a_failing_slide():
    def process(slide):
        if slide == "bad":
            raise ValueError("boom")
        return {"slide": slide, "n_classes_stored": 3, "n_classes_recomputed": 3, "max_abs_persistence_diff": 0.0}

    rows = pd1.check_rows(["ok", "bad", "ok2"], process)
    df = pd.DataFrame(rows, columns=CHECK_COLS)
    assert list(df["slide"]) == ["ok", "bad", "ok2"]
    bad = df.set_index("slide").loc["bad"]
    assert np.isnan(bad["max_abs_persistence_diff"]) and "ValueError: boom" in bad["error"]
    assert df.set_index("slide").loc["ok", "error"] == ""
