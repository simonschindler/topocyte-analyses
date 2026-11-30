"""togl_render.py and togl_fm_render.py on a 3-slide synthetic fixture: value-encoded layers and fold-model refs."""
import contextlib
import json

import numpy as np
import pandas as pd
import pytest

import field_layers as fl
import scar_fields as sf
import togl_fm_render as fr
import togl_graphs as tg
import togl_render as tr

SLIDES = ["GTEX-A", "GTEX-B", "GTEX-C"]
FOLDS = {"GTEX-A": 0, "GTEX-B": 1, "GTEX-C": 1}
STAGE = {"GTEX-A": 1, "GTEX-B": 3, "GTEX-C": 4}
TYPES = ["Hepatocyte", "Fibroblasts", "Lymphocytes"]
K = 2
GRID = sf.Grid((1000.0, 2000.0), tg.BIN_UM / sf.UM_PER_PX, (6, 7))
STEP = 1 / 65534


def _export(rng, n, attr=False, h1=False, fold=0):
    d = {"F": rng.normal(size=(n, K)), "pers": np.abs(rng.normal(size=(n, K))), "fold": np.int64(fold),
         "pred": np.float64(2.5)}
    if attr:
        a = rng.normal(size=(n, K))
        a[rng.random(a.shape) < 0.3] = 0.0
        d["attr"] = a
    if h1:
        h = np.abs(rng.normal(size=(n, K)))
        h[rng.random(h.shape) < 0.4] = 0.0
        d["h1_pers"], d["h1_attr"] = h, rng.normal(size=(n, K))
    return d


def _fm_graph():
    ij = np.array([(i, j) for i in range(3) for j in range(3)] + [(i, j) for i in range(2) for j in range(2)])
    tissue = np.array([1] * 9 + [2] * 4)
    return {"origin": np.array([[1, 1000.0, 2000.0], [2, 1700.0, 2100.0]]), "tissue": tissue, "ij": ij}


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    out = tmp_path / "out"
    togl, fm, togl_sym, fm_sym = (out / n for n in ("togl", "togl_fm", "togl_sym", "togl_fm_sym"))
    cells = np.array([(r, c) for r in range(1, 5) for c in range(1, 6)])  # 20 composition nodes on GRID
    n_fm = len(_fm_graph()["ij"])
    for s in SLIDES:
        f = FOLDS[s]
        (togl / "graphs").mkdir(parents=True, exist_ok=True)
        np.savez(togl / "graphs" / f"{s}.npz", rc=cells, x=rng.random((len(cells), len(TYPES) + 1)))
        (fm / "graphs").mkdir(parents=True, exist_ok=True)
        np.savez(fm / "graphs" / f"{s}.npz", **_fm_graph())
        for folder, n, kw in [(togl / "filtrations", len(cells), {}),
                              (togl / "filtrations_togl_regstrong", len(cells), {"attr": True}),
                              (fm / "filtrations", n_fm, {}),
                              (fm / "filtrations_togl_regv2", n_fm, {"attr": True}),
                              (togl_sym / "filtrations", len(cells), {}),
                              (togl_sym / "filtrations_gfl_h01", len(cells), {"attr": True, "h1": True}),
                              (fm_sym / "filtrations", n_fm, {}),
                              (fm_sym / "filtrations_gfl", n_fm, {"attr": True})]:
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(folder / f"{s}.npz", **_export(rng, n, fold=f, **kw))

    @contextlib.contextmanager
    def cohort_cells():
        yield TYPES, lambda slide: GRID

    monkeypatch.setattr(tr, "cohort_cells", cohort_cells)
    monkeypatch.setattr(tr, "TOGL", togl)
    monkeypatch.setattr(tr, "OUT", togl / "viewer")
    monkeypatch.setattr(fr, "cell_types", lambda: TYPES)
    monkeypatch.setattr(fr, "FM_G", fm)
    monkeypatch.setattr(fr, "COMP_G", togl)
    monkeypatch.setattr(tg, "slides", lambda: pd.DataFrame({"slide": SLIDES, "stage": [STAGE[s] for s in SLIDES]}))

    def run_fm(sym):
        monkeypatch.setattr(fr, "SYM", sym)
        monkeypatch.setattr(fr, "FM", fm_sym if sym else fm)
        monkeypatch.setattr(fr, "COMP", togl_sym if sym else togl)
        monkeypatch.setattr(fr, "OUT", (fm_sym if sym else fm) / "viewer")
        fr.main()
        return (fm_sym if sym else fm) / "viewer"

    return {"togl": togl, "fm": fm, "togl_sym": togl_sym, "fm_sym": fm_sym, "run_fm": run_fm}


def _decoded(folder, slide, entry):
    return fl.decode((folder / slide / f"{entry['name']}.png").read_bytes(), entry["lo"], entry["hi"])


def _close(got, want, entry):
    assert np.array_equal(np.isnan(got), np.isnan(want)), entry["name"]
    fin = np.isfinite(want)
    tol = (entry["hi"] - entry["lo"]) * STEP + 1e-9
    assert np.all(np.abs(got[fin] - want[fin]) <= tol), entry["name"]


def _check_all_entries(viewer):
    for s in SLIDES:
        meta = json.loads((viewer / s / "fields.json").read_text())
        assert meta["fields"], s
        for e in meta["fields"]:
            assert e["encoding"] == "u16rg", e["name"]
            assert (viewer / "ref" / f"{e['ref']}.json").is_file(), e["ref"]
            assert (viewer / s / f"{e['name']}.png").is_file()
            if "_attr_" in e["name"] or "_h1attr_" in e["name"]:
                assert e["diverging"] is True and e["cmap"] == "RdBu_r", e["name"]
            else:
                assert e["diverging"] is False, e["name"]
        if "layers" in meta:
            assert set(meta["layers"]) == {e["name"] for e in meta["fields"]}


def test_render_writes_u16_layers_and_refs(fixture):
    togl = fixture["togl"]
    tr.main()
    viewer = togl / "viewer"
    _check_all_entries(viewer)
    rc = np.load(togl / "graphs" / f"{SLIDES[0]}.npz")["rc"]
    for s in SLIDES:
        meta = json.loads((viewer / s / "fields.json").read_text())
        names = [e["name"] for e in meta["fields"]]
        assert names == ["si_share"] + [f"filt_{j}" for j in range(K)] + [f"pers_{j}" for j in range(K)]
        z = np.load(togl / "filtrations" / f"{s}.npz")
        for e in meta["fields"]:
            if e["name"].startswith(("filt_", "pers_")):
                j = int(e["name"].split("_")[1])
                src = z["F"] if e["name"].startswith("filt_") else z["pers"]
                want = np.full(GRID.shape, np.nan)
                want[rc[:, 0], rc[:, 1]] = src[:, j]
                _close(_decoded(viewer, s, e), want, e)
                assert e["ref"] == f"{e['name']}__fold{FOLDS[s]}"
            else:
                assert e["ref"] == "si_share__cohort"
        assert meta["fields"][1]["label"].startswith(f"Learned filtration 1 (fold {FOLDS[s]} model; ρ with")
    ref = json.loads((viewer / "ref" / "filt_0__fold1.json").read_text())
    assert ref["n_slides"] == 2 and ref["label"] == "cohort: 2 slides held out by fold model 1"
    F = [np.load(togl / "filtrations" / f"{s}.npz")["F"][:, 0] for s in SLIDES if FOLDS[s] == 1]
    assert np.allclose(ref["percentiles"], fl.ref_percentiles(F), atol=1e-5)
    coh = json.loads((viewer / "ref" / "si_share__cohort.json").read_text())
    assert coh["n_slides"] == 3 and coh["label"] == "cohort: all 3 benchmark slides"
    assert list(pd.read_csv(togl / "viewer_slides.csv")["slide"]) == ["GTEX-C", "GTEX-B", "GTEX-A"]


@pytest.mark.parametrize("sym", [False, True])
def test_fm_render_writes_u16_layers_and_refs(fixture, sym):
    tr.main()
    viewer = fixture["run_fm"](sym)
    _check_all_entries(viewer)
    fm_exports = fixture["fm_sym" if sym else "fm"] / "filtrations"
    for s in SLIDES:
        meta = json.loads((viewer / s / "fields.json").read_text())
        by = {e["name"]: e for e in meta["fields"]}
        z = np.load(fixture["fm"] / "graphs" / f"{s}.npz")
        e = np.load(fm_exports / f"{s}.npz")
        for j in range(K):
            want = fr.tile_raster(z, e["F"][:, j])[0]
            _close(_decoded(viewer, s, by[f"fm_filt_{j}"]), want, by[f"fm_filt_{j}"])
            assert by[f"fm_filt_{j}"]["ref"] == f"fm_filt_{j}__fold{FOLDS[s]}"
        assert "si_share" in by and by["si_share"]["ref"] == "si_share__cohort"
        assert meta["layers"]["si_share"]["shape"] == list(GRID.shape)
        assert any(n.startswith("filt_") for n in by) != sym
        if sym:
            h = np.load(fixture["togl_sym"] / "filtrations_gfl_h01" / f"{s}.npz")
            rc = np.load(fixture["togl"] / "graphs" / f"{s}.npz")["rc"]
            ent = by["comp_gflh1_h1attr_1"]
            want = np.full(GRID.shape, np.nan)
            want[rc[:, 0], rc[:, 1]] = np.where(h["h1_pers"][:, 1] == 0, np.nan, h["h1_attr"][:, 1])
            _close(_decoded(viewer, s, ent), want, ent)
            assert ent["ref"] == f"comp_gflh1_h1attr_1__fold{FOLDS[s]}"
            a = np.load(fixture["fm_sym"] / "filtrations_gfl" / f"{s}.npz")["attr"][:, 0]
            ent = by["fm_gfl_attr_0"]
            want = fr.tile_raster(z, np.where(a == 0, np.nan, a))[0]
            _close(_decoded(viewer, s, ent), want, ent)
            assert {"comp_filt_0", "comp_gflh1_h1_0", "fm_gfl_filt_0"} <= set(by)
        else:
            assert {"fm_regv2_attr_0", "comp_reg_attr_1", "filt_1"} <= set(by)
    ref = json.loads((viewer / "ref" / "fm_filt_0__fold1.json").read_text())
    assert ref["n_slides"] == 2 and ref["label"] == "cohort: 2 slides held out by fold model 1"
    assert json.loads((viewer / "ref" / "si_share__cohort.json").read_text())["n_slides"] == 3
    assert (fixture["fm_sym" if sym else "fm"] / "filtration_celltypes.csv").is_file()
