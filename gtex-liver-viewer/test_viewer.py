"""Tests of the viewer's server: the slide table, the cells blob, the blank canvas, the slide-file lookup, the
clusterings and the saved e-means labels."""

import json
import struct

import numpy as np
import pandas as pd
import pytest

import serve

c = serve.c  # the chromatic-domains study's common module, which serve puts on the path


def test_groups_are_the_pilot_conditions_then_the_two_left_out():
    assert (*c.CONDITIONS, "necrosis", "unclassified") == serve.GROUPS


def test_slide_table_orders_by_group_then_id_and_keeps_each_slides_rows():
    pathology = pd.DataFrame(
        {
            "slide_id": ["S3", "S1", "S2", "S4"],
            "group": ["cirrhosis", "unclassified", "healthy", "healthy"],
        }
    )
    table = serve.slide_table(pathology, ["S1", "S2", "S3", "S4"], np.array([0, 10, 25, 40, 41]), {"S2"})
    assert table["slide_id"].tolist() == ["S2", "S4", "S3", "S1"]
    assert table["start"].tolist() == [10, 40, 25, 0]
    assert table["n_cells"].tolist() == [15, 1, 15, 10]
    assert table["pilot"].tolist() == [True, False, False, False]


def test_slide_table_refuses_an_unknown_group_or_different_slides():
    bounds = np.array([0, 5, 9])
    with pytest.raises(ValueError, match="not in GROUPS"):
        serve.slide_table(
            pd.DataFrame({"slide_id": ["S1", "S2"], "group": ["healthy", "tumour"]}), ["S1", "S2"], bounds, set()
        )
    with pytest.raises(ValueError, match="same slides"):
        serve.slide_table(
            pd.DataFrame({"slide_id": ["S1", "S3"], "group": ["healthy", "healthy"]}), ["S1", "S2"], bounds, set()
        )
    with pytest.raises(ValueError, match="bounds"):
        serve.slide_table(pd.DataFrame({"slide_id": ["S1"], "group": ["healthy"]}), ["S1"], bounds, set())


def test_cells_blob_layout():
    xy = np.array([[1.5, 2.0], [3.0, 4.25], [65735.5, 37220.0]], dtype=np.float32)
    types = np.array([0, 13, 5], dtype=np.uint8)
    blob = serve.cells_blob(xy, types)
    n = struct.unpack_from("<I", blob)[0]
    assert n == 3 and len(blob) == 4 + 9 * n
    assert np.array_equal(np.frombuffer(blob, "<f4", 2 * n, 4).reshape(n, 2), xy)
    assert np.array_equal(np.frombuffer(blob, np.uint8, n, 4 + 8 * n), types)
    with pytest.raises(ValueError, match="coordinates"):
        serve.cells_blob(xy[:2], types)


def test_cloud_extent_holds_every_cell_with_the_margin():
    assert serve.cloud_extent(np.array([[0.0, 0.0], [10.2, 3.0]])) == (11 + serve.MARGIN_PX, 3 + serve.MARGIN_PX)
    assert serve.cloud_extent(np.zeros((0, 2))) == (2 * serve.MARGIN_PX, 2 * serve.MARGIN_PX)
    with pytest.raises(ValueError, match="negative"):
        serve.cloud_extent(np.array([[-1.0, 2.0]]))


def test_find_wsis_matches_cohort_slides_by_file_name(tmp_path):
    for name in ("GTEX-A.svs", "GTEX-B.TIFF", "GTEX-C.txt", "GTEX-Z.svs", "notes.svs"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "GTEX-D.svs").mkdir()
    found = serve.find_wsis(tmp_path, {"GTEX-A", "GTEX-B", "GTEX-C", "GTEX-D"})
    assert found == {"GTEX-A": tmp_path / "GTEX-A.svs", "GTEX-B": tmp_path / "GTEX-B.TIFF"}
    (tmp_path / "GTEX-A.ndpi").write_bytes(b"")
    with pytest.raises(ValueError, match="two slide files for GTEX-A"):
        serve.find_wsis(tmp_path, {"GTEX-A"})


def test_wsi_dir_must_be_a_folder(tmp_path):
    with pytest.raises(SystemExit):
        serve.parse_args(["--wsi-dir", str(tmp_path / "missing")])
    assert serve.parse_args(["--wsi-dir", str(tmp_path)]).wsi_dir == tmp_path
    assert serve.parse_args([]).wsi_dir is None


def test_um_per_px_comes_from_the_slide_file_else_the_cohorts_assumption():
    assert serve.slide_um_per_px({"openslide.mpp-x": "0.2527"}) == (0.2527, "slide file")
    for properties in ({}, {"openslide.mpp-x": "0"}, {"openslide.mpp-x": "n/a"}, {"openslide.mpp-x": "inf"}):
        assert serve.slide_um_per_px(properties) == (c.PX_UM, "assumed")


def test_ball_class_counts_use_closed_balls_with_the_cell_itself():
    xy = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0], [100.0, 0.0]])
    classes = np.array([0, 2, 2, 1])
    counts = serve.ball_class_counts(xy, classes, radius_px=5.0)
    assert counts.tolist() == [[1, 0, 2, 0], [1, 0, 2, 0], [1, 0, 2, 0], [0, 1, 0, 0]]
    features = serve.level1(counts)
    assert np.allclose(features[0], [np.log10(3), 1 / 3, 0, 2 / 3, 0], rtol=0, atol=1e-15)
    assert np.allclose(features[3], [0, 0, 1, 0, 0], rtol=0, atol=1e-15)


def test_composition_clusters_number_clusters_by_size_and_skip_constant_columns():
    rng = np.random.default_rng(0)
    big = rng.normal(0.0, 0.1, size=(300, 2))
    small = rng.normal(5.0, 0.1, size=(100, 2))
    features = np.column_stack([np.vstack([small, big]), np.full(400, 0.25)])  # the third column is constant
    labels, used = serve.composition_clusters(features, 2)
    assert used == [0, 1]
    assert labels.dtype == np.uint8 and labels[:100].tolist() == [1] * 100 and labels[100:].tolist() == [0] * 300
    profiles = serve.cluster_profiles(np.column_stack([np.zeros(400), features[:, :2], np.zeros((400, 2))]), labels, 2)
    assert [p["n"] for p in profiles] == [300, 100]
    with pytest.raises(ValueError, match="k must be"):
        serve.composition_clusters(features, 11)
    with pytest.raises(ValueError, match="constant"):
        serve.composition_clusters(np.ones((10, 3)), 2)


def test_cluster_request_reads_k_density_and_radius():
    assert serve.cluster_request({"k": ["4"]}) == (4, True, c.DELTA_UM)
    assert serve.cluster_request({"k": ["10"], "density": ["0"], "radius": ["75.5"]}) == (10, False, 75.5)
    for query, message in (
        ({"k": ["1"]}, "k must be from"),
        ({"k": ["4.5"]}, "whole number"),
        ({}, "whole number"),
        ({"k": ["4"], "radius": ["5"]}, "radius must be from"),
        ({"k": ["4"], "radius": ["nan"]}, "radius must be from"),
        ({"k": ["4"], "radius": ["600"]}, "radius must be from"),
    ):
        with pytest.raises(ValueError, match=message):
            serve.cluster_request(query)


def test_kmeans_by_size_refuses_too_few_rows_and_numbers_by_size():
    X = np.array([[0.0], [0.1], [0.2], [9.0]])
    assert serve.kmeans_by_size(X, 2).tolist() == [0, 0, 0, 1]
    with pytest.raises(ValueError, match="cannot form"):
        serve.kmeans_by_size(X[:1], 2)


def pack(labels: np.ndarray) -> np.ndarray:
    """The e-means study's ``cluster.pack``: two labels per byte, the even rows in the high half."""
    padded = np.append(labels, np.uint8(0)) if len(labels) % 2 else labels
    return (padded[0::2] << 4) | padded[1::2]


def test_unpack_rows_reads_any_row_range_of_two_labels_per_byte():
    labels = np.array([3, 15, 0, 9, 7, 1, 12], dtype=np.uint8)
    packed = pack(labels)
    for start, end in ((0, 7), (1, 6), (3, 4), (2, 2), (6, 7), (1, 2)):
        assert serve.unpack_rows(packed, start, end).tolist() == labels[start:end].tolist()
    with pytest.raises(ValueError, match="packed labels"):
        serve.unpack_rows(packed, 5, 9)


def test_emeans_request_reads_the_set_and_k():
    assert serve.emeans_request({"set": ["composition+density"], "k": ["3"]}) == ("composition+density", 3)
    with pytest.raises(ValueError, match="set must be one of"):
        serve.emeans_request({"set": ["shape"], "k": ["3"]})
    with pytest.raises(ValueError, match="k must be from"):
        serve.emeans_request({"set": ["density"], "k": ["11"]})


def test_emeans_clusters_code_by_cohort_size_and_keep_the_saved_labels():
    def profile(n: int) -> dict:
        fractions = dict(zip(c.CLASSES, (0.7, 0.1, 0.1, 0.1), strict=True))
        return {
            "n": n,
            "share": n / 60,
            "cells_per_ball": 100.0,
            "class_fractions": fractions,
            "kept_fractions": [1.0] * 10,
        }

    profiles = [profile(10), profile(30), profile(20)]
    codes, entries = serve.emeans_clusters(profiles, np.array([0, 1, 2, 1], dtype=np.uint8), 3)
    assert codes.tolist() == [2, 0, 1, 0]
    assert [e["label"] for e in entries] == [1, 2, 0] and [e["n"] for e in entries] == [2, 1, 1]
    assert [e["cohort_n"] for e in entries] == [30, 20, 10]
    with pytest.raises(RuntimeError, match="not below k"):
        serve.emeans_clusters(profiles, np.array([3], dtype=np.uint8), 3)
    with pytest.raises(ValueError, match="profiles for k"):
        serve.emeans_clusters(profiles[:2], np.array([0], dtype=np.uint8), 3)


def test_load_emeans_reads_each_sets_summary_and_its_worse_fits(tmp_path):
    assert serve.load_emeans(tmp_path) is None
    gap, clusters, check = {"settings": {"radius_um": 150.0}, "sets": {}}, {}, {"sets": {}}
    for name in serve.EMEANS_SETS:
        gap["sets"][name] = {"features": {"columns": ["a", "b"]}, "k_tibshirani": 3, "n_cells": 5}
        clusters[name] = {"clusters": {"2": []}}
        check["sets"][name] = {"k": [1, 2, 3], "log_ratio_run_to_kmeans": [0.0, 0.0431, 0.0019]}
        np.savez(tmp_path / serve.emeans_file(name), n_cells=np.int64(5))
    for file, data in (("gap.json", gap), ("clusters.json", clusters), ("kmeans_check.json", check)):
        (tmp_path / file).write_text(json.dumps(data))
    out = serve.load_emeans(tmp_path)
    assert list(out) == list(serve.EMEANS_SETS)
    assert out["density"]["worse"] == {2: 0.0431} and out["density"]["k_tibshirani"] == 3


def test_npz_memmap_maps_a_stored_member_and_refuses_a_compressed_one(tmp_path):
    rho = np.linspace(0.5, 9.5, 1001)
    np.savez(tmp_path / "stored.npz", other=np.arange(3), rho=rho)
    mapped = serve.npz_memmap(tmp_path / "stored.npz", "rho")
    assert isinstance(mapped, np.memmap) and mapped.dtype == rho.dtype and np.array_equal(mapped, rho)
    np.savez_compressed(tmp_path / "compressed.npz", rho=rho)
    with pytest.raises(ValueError, match="compressed"):
        serve.npz_memmap(tmp_path / "compressed.npz", "rho")


def test_density_codes_are_the_last_density_slice_that_keeps_the_cell():
    deciles = np.array([0.0, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    rho = np.array([0.0, 9.99, 10.0, 55.0, 89.9, 90.0, 1e6])
    assert serve.density_codes(rho, deciles).tolist() == [0, 0, 1, 5, 8, 9, 9]


def test_density_blob_layout():
    rho = np.array([0.5, 1200.25, 4100.0])
    bins = np.array([0, 1, 9], dtype=np.uint8)
    blob = serve.density_blob(rho, bins)
    n = struct.unpack_from("<I", blob)[0]
    assert n == 3 and len(blob) == 4 + 5 * n
    assert np.array_equal(np.frombuffer(blob, "<f4", n, 4), rho.astype(np.float32))
    assert np.array_equal(np.frombuffer(blob, np.uint8, n, 4 + 4 * n), bins)
    with pytest.raises(ValueError, match="densities"):
        serve.density_blob(rho[:2], bins)


def test_voronoi_areas_of_a_square_lattice_are_its_squares_and_the_hull_has_none():
    # 7 × 7 points 3 px apart, far from the origin: every four neighbours are cocircular, the triangulation's
    # worst case, and the 24 points on the outer square (corners and edges alike) have unbounded cells.
    grid = np.arange(7) * 3.0 + 40_000.5
    xy = np.array([(x, y) for x in grid for y in grid])
    area = serve.voronoi_areas(xy)
    border = np.isin(xy[:, 0], grid[[0, -1]]) | np.isin(xy[:, 1], grid[[0, -1]])
    assert border.sum() == 24 and np.all(np.isnan(area[border]))
    np.testing.assert_allclose(area[~border], 9.0, rtol=1e-9)


def test_voronoi_areas_of_a_hexagonal_lattice_are_its_hexagons():
    s = 2.0
    xy = np.array([(i * s + (j % 2) * s / 2, j * s * np.sqrt(3) / 2) for j in range(9) for i in range(9)])
    area = serve.voronoi_areas(xy)
    inner = [9 * j + i for j in range(2, 7) for i in range(2, 7)]
    np.testing.assert_allclose(area[inner], s * s * np.sqrt(3) / 2, rtol=1e-9)


def test_voronoi_areas_are_scipys_voronoi_polygons():
    from scipy.spatial import ConvexHull, Voronoi

    xy = np.random.default_rng(3).uniform(0, 500, size=(400, 2))
    vor = Voronoi(xy)
    expected = np.full(len(xy), np.nan)
    for i, r in enumerate(vor.point_region):
        region = vor.regions[r]
        if region and -1 not in region:
            expected[i] = ConvexHull(vor.vertices[region]).volume
    area = serve.voronoi_areas(xy)
    assert np.array_equal(np.isnan(area), np.isnan(expected)) and np.isfinite(area).sum() > 350
    np.testing.assert_allclose(area, expected, rtol=1e-9)


def test_voronoi_areas_leave_out_shared_positions_and_need_three_points_off_a_line():
    xy = np.random.default_rng(4).uniform(0, 100, size=(60, 2))
    twin = np.vstack([xy, xy[[30]]])  # a 61st cell at the 31st cell's position: neither has a cell of its own
    area = serve.voronoi_areas(twin)
    assert np.isnan(area[30]) and np.isnan(area[60])
    np.testing.assert_allclose(np.delete(area[:60], 30), np.delete(serve.voronoi_areas(xy), 30), rtol=1e-12)
    assert np.all(np.isnan(serve.voronoi_areas(xy[:2])))
    assert np.all(np.isnan(serve.voronoi_areas(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]))))
    assert serve.voronoi_areas(np.zeros((0, 2))).shape == (0,)


def test_voronoi_density_is_cells_per_mm2_and_its_codes_mark_cells_without_one():
    grid = np.arange(5) * 3.0
    xy = np.array([(x, y) for x in grid for y in grid])
    rho = serve.voronoi_density(xy, um_per_px=0.5)  # a 3 px square is 1.5 µm on a side
    np.testing.assert_allclose(rho[12], 1e6 / 1.5**2, rtol=1e-9)
    assert np.isnan(rho[0])
    deciles = np.array([5.0, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    codes = serve.voronoi_codes(np.array([0.5, np.nan, 15.0, 1e9]), deciles)
    assert codes.dtype == np.uint8 and codes.tolist() == [0, serve.VORONOI_NONE, 1, 9]
    assert serve.VORONOI_NONE == serve.DENSITY_BINS


def test_nearest_others_are_the_k_nearest_cells_without_the_cell_itself():
    xy = np.random.default_rng(5).uniform(0, 100, size=(200, 2))
    distances = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    np.fill_diagonal(distances, np.inf)
    nbrs = serve.nearest_others(xy, 5)
    assert nbrs.shape == (200, 5)
    assert np.array_equal(nbrs, np.argsort(distances, axis=1)[:, :5])
    twin = np.vstack([xy, xy[[7]]])  # a 201st cell at the 8th cell's position: each is the other's nearest
    nbrs = serve.nearest_others(twin, 5)
    assert nbrs[7, 0] == 200 and nbrs[200, 0] == 7 and 7 not in nbrs[7] and 200 not in nbrs[200]
    with pytest.raises(ValueError, match="cells"):
        serve.nearest_others(xy[:5], 5)


def test_homotypic_fraction_and_local_entropy_tell_the_four_regimes_apart():
    labels = np.array([0, 0, 0, 0, 1, 1, 2, 3])
    nbrs = np.array([
        [1, 2, 3, 1],  # a core: its own type all round
        [0, 2, 4, 5],  # a two-way border: half its own type, half one other
        [6, 7, 4, 1],  # a hub: one of each of the four types
        [0, 0, 0, 0],
        [0, 1, 2, 3],  # a lone infiltrator: all of one foreign type
        [0, 1, 2, 3],
        [0, 1, 2, 3],
        [0, 1, 2, 3],
    ])
    np.testing.assert_array_equal(serve.homotypic_counts(labels, nbrs), [4, 2, 1, 4, 0, 0, 0, 0])
    entropy = serve.local_entropy(labels, nbrs, 4)
    np.testing.assert_allclose(entropy[[0, 1, 2, 4]], [0.0, 0.5, 1.0, 0.0], atol=1e-15)
    assert np.all((entropy >= 0) & (entropy <= 1))


def test_unit_and_homotypic_codes_bin_by_tenths():
    codes = serve.unit_codes(np.array([0.0, 0.0999, 0.1, 0.5, np.log(2) / np.log(4), 0.95, 1.0]))
    assert codes.dtype == np.uint8 and codes.tolist() == [0, 0, 1, 5, 5, 9, 9]
    homotypic = serve.homotypic_codes(np.arange(16), 15)  # the fractions 0, 1/15, ..., 1, binned without rounding
    assert homotypic.dtype == np.uint8 and homotypic.tolist() == [0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 8, 8, 9, 9]


def test_neighbourhood_request_reads_k_and_the_labels():
    assert serve.neighbourhood_request({}) == (serve.NEIGHBOURS, "types")
    assert serve.neighbourhood_request({"k": ["20"], "by": ["classes"]}) == (20, "classes")
    for query in ({"k": ["1"]}, {"k": ["101"]}, {"k": ["x"]}, {"by": ["genes"]}):
        with pytest.raises(ValueError):
            serve.neighbourhood_request(query)


def test_homotypic_excess_and_kl_divergence_measure_against_the_slides_composition():
    labels = np.array([0, 0, 0, 0, 1, 1, 2, 3])  # the slide's shares: 1/2, 1/4, 1/8, 1/8
    shares = serve.slide_shares(labels, 5)
    np.testing.assert_array_equal(shares, [0.5, 0.25, 0.125, 0.125, 0.0])
    nbrs = np.array([[1, 2, 3, 1], [0, 2, 4, 5], [6, 7, 4, 1], [0, 0, 0, 0], [0, 1, 2, 3], [0, 1, 2, 3],
                     [0, 1, 2, 3], [0, 1, 2, 3]])  # core, border, hub, ..., lone infiltrators
    excess = serve.homotypic_excess(serve.homotypic_counts(labels, nbrs), 4, labels, shares)
    np.testing.assert_allclose(excess, [0.5, 0.0, -0.25, 0.5, -0.25, -0.25, -0.125, -0.125], atol=1e-15)
    kl = serve.kl_divergence(labels, nbrs, shares)
    log2 = np.log(2)
    np.testing.assert_allclose(kl[[0, 1, 2, 4, 6]], [log2, log2 / 2, log2 / 4, log2, log2], atol=1e-12)
    # a neighbourhood with the slide's own composition is not unusual at all
    assert serve.kl_divergence(np.array([0, 1, 0, 1]), np.array([[1, 2]] * 4), np.array([0.5, 0.5]))[0] == 0
    # against the definition, on random labels
    rng = np.random.default_rng(6)
    labels = rng.integers(0, 5, 300)
    nbrs = rng.integers(0, 300, size=(300, 7))
    shares = serve.slide_shares(labels, 5)
    p = np.stack([(labels[nbrs] == j).mean(axis=1) for j in range(5)], axis=1)
    direct = np.where(p > 0, p * np.log(np.where(p > 0, p, 1) / shares), 0).sum(axis=1)
    np.testing.assert_allclose(serve.kl_divergence(labels, nbrs, shares), direct, atol=1e-12)


def test_excess_and_kl_codes():
    excess = serve.excess_codes(np.array([-1.0, -0.91, -0.9, -0.2, 0.0, 0.099, 0.1, 0.5, 0.95, 1.0]))
    assert excess.dtype == np.uint8 and excess.tolist() == [0, 0, 1, 4, 5, 5, 6, 8, 10, 10]
    assert serve.excess_codes(np.array([0.0]))[0] == len(serve.EXCESS_EDGES) // 2  # chance is the middle bin
    kl = serve.kl_codes(serve.KL_STEP * np.array([0.0, 0.999, 1.0, 4.0, 9.0, 20.0]))
    assert kl.dtype == np.uint8 and kl.tolist() == [0, 0, 1, 4, 9, 9]


def test_neighbourhood_blob_layout():
    values = [np.array(v) for v in ([0.0, 0.5, 1.0], [0.25, 1.0, 0.0], [-0.5, 0.0, 0.5], [0.0, 0.7, 3.0])]
    codes = [np.array(c, np.uint8) for c in ([0, 5, 9], [2, 9, 0], [2, 5, 8], [0, 2, 9])]
    blob = serve.neighbourhood_blob(values, codes)
    n = struct.unpack_from("<I", blob)[0]
    assert n == 3 and len(blob) == 4 + 4 * 5 * n
    for j, (v, cj) in enumerate(zip(values, codes, strict=True)):
        assert np.array_equal(np.frombuffer(blob, "<f4", n, 4 + 4 * n * j), v.astype(np.float32))
        assert np.array_equal(np.frombuffer(blob, np.uint8, n, 4 + 16 * n + n * j), cj)
    with pytest.raises(ValueError, match="one per cell"):
        serve.neighbourhood_blob(values, [codes[0][:2], *codes[1:]])


def test_threshold_curve_puts_the_deciles_at_every_hundredth_step():
    levels = np.linspace(0, 1, serve.CURVE_STEPS + 1)
    curve = 1000 * levels**2
    deciles = curve[::100][:10] + 1e-9  # the study's deciles differ from its curve in the last digits
    out = serve.threshold_curve(curve, levels, deciles)
    assert np.array_equal(out[0:1000:100], deciles) and out[1] == curve[1] and out[-1] == curve[-1]
    with pytest.raises(ValueError, match="levels"):
        serve.threshold_curve(curve[:-1], levels[:-1], deciles)
    with pytest.raises(ValueError, match="does not rise"):
        serve.threshold_curve(curve, levels, deciles[::-1])


def test_load_notes_keeps_empty_fields_as_empty_text(tmp_path):
    path = tmp_path / "pathology.csv"
    path.write_text(
        "slide_id,group,label,label_reason,categories,notes,quality_flag,n_cells\n"
        'S1,cirrhosis,cirrhosis,curated,"cirrhosis, fibrosis","2 pieces; cirrhosis",,10\n'
        "S2,unclassified,other,none,,,preservation,5\n"
    )
    assert serve.load_notes(path) == {
        "S1": {"categories": "cirrhosis, fibrosis", "notes": "2 pieces; cirrhosis", "quality_flag": ""},
        "S2": {"categories": "", "notes": "", "quality_flag": "preservation"},
    }


def test_load_donors_reads_sex_age_and_hardy_scale_and_refuses_a_slide_twice(tmp_path):
    path = tmp_path / "liver_cohort.csv"
    header = "Tissue Sample ID,Tissue,Subject ID,Sex,Age Bracket,Hardy Scale,Pathology Categories,Pathology Notes\n"
    path.write_text(header + 'S1,Liver,D1,female,60-69,Slow death,cirrhosis,"2 pieces, cirrhosis"\n')
    assert serve.load_donors(path) == {"S1": {"sex": "female", "age_bracket": "60-69", "hardy_scale": "Slow death"}}
    path.write_text(header + "S1,Liver,D1,female,60-69,Slow death,,\nS1,Liver,D1,male,20-29,Ventilator case,,\n")
    with pytest.raises(ValueError, match="twice"):
        serve.load_donors(path)


def test_colocalization_request_reads_k_labels_neighbour_type_and_score():
    n_labels = {"types": 14, "classes": 4}
    assert serve.colocalization_request({}, n_labels) == (serve.NEIGHBOURS, "types", None, "shrunk")
    query = {"k": ["20"], "by": ["classes"], "of": ["3"], "score": ["raw"]}
    assert serve.colocalization_request(query, n_labels) == (20, "classes", 3, "raw")
    for query in ({"of": ["4"], "by": ["classes"]}, {"of": ["x"]}, {"score": ["mean"]}, {"k": ["1"]}):
        with pytest.raises(ValueError):
            serve.colocalization_request(query, n_labels)


def test_colocalization_codes_bin_as_the_excess_and_mark_no_estimate():
    codes = serve.colocalization_codes(np.array([-1.0, 0.0, 0.95, np.nan]))
    assert codes.tolist() == [0, 5, 10, serve.COLOCALIZATION_NONE]


def test_load_colocalization_reads_the_cohort_sums_and_refuses_a_misshapen_file(tmp_path):
    assert serve.load_colocalization(tmp_path / "missing.json") is None
    fit = {"labels": ["a", "b"], "pair_excess": [[[1, -1], [0, 2]], [[1, 1], [1, 1]]], "target_excess": [[1, 1], [2, 2]]}
    data = {"k": [2, 3], "n_slides": 2, "label_sets": {"classes": fit}}
    path = tmp_path / "scale.json"
    path.write_text(json.dumps(data))
    loaded = serve.load_colocalization(path)
    assert loaded["k"] == [2, 3] and loaded["n_slides"] == 2 and loaded["classes"]["pair"].shape == (2, 2, 2)
    fit["target_excess"] = [[1, 1]]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="sums"):
        serve.load_colocalization(path)


def field_server(fields_dir, slides=("S1",)):
    """A server over a stand-in library whose one cohort holds ``slides``, serving ``fields_dir``; (base URL, stop)."""
    import threading
    from http.server import ThreadingHTTPServer
    from types import SimpleNamespace

    cohort = SimpleNamespace(by_id={s: None for s in slides})
    library = SimpleNamespace(get=lambda tissue, warm=True: cohort)
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(library, fields_dir=fields_dir))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def stop():
        server.shutdown()
        server.server_close()

    return f"http://127.0.0.1:{server.server_address[1]}", stop


def fetch(url):
    """(status, body) of a GET, an HTTP error's status included."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def test_fieldref_serves_sidecar(tmp_path):
    (tmp_path / "ref").mkdir()
    ref = {"label": "fold 0 training slides", "n_slides": 3, "percentiles": [float(i) for i in range(101)]}
    (tmp_path / "ref" / "scar.f0.json").write_text(json.dumps(ref))
    base, stop = field_server(tmp_path)
    try:
        status, body = fetch(f"{base}/api/fieldref/scar.f0")
        assert status == 200 and json.loads(body) == ref
        assert fetch(f"{base}/api/fieldref/missing")[0] == 404
    finally:
        stop()


def test_fieldref_rejects_bad_key(tmp_path):
    (tmp_path / "ref").mkdir()
    (tmp_path / "x.json").write_text("{}")  # what ../x would reach
    (tmp_path / "ref" / "ok.json").write_text("{}")
    base, stop = field_server(tmp_path)
    try:
        for key in ("../x", "..%2Fx", "a%20b", "ok%00"):
            assert fetch(f"{base}/api/fieldref/{key}")[0] == 404, key
    finally:
        stop()
    base, stop = field_server(None)  # no --fields: nothing to serve
    try:
        assert fetch(f"{base}/api/fieldref/ok")[0] == 404
    finally:
        stop()


def test_field_png_served_unchanged_for_u16rg(tmp_path):
    import io
    import sys
    from pathlib import Path

    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gtex-liver-topo-gnn"))
    import field_layers

    values = np.linspace(0, 1, 12).reshape(3, 4)
    values[1, 1] = np.nan
    png, lo, hi = field_layers.encode(values)
    (tmp_path / "S1").mkdir()
    (tmp_path / "S1" / "v.png").write_bytes(png)
    meta = {"origin_px": [0, 0], "bin_px": 10, "shape": [3, 4], "params": {"bin_um": 5},
            "fields": [field_layers.layer_entry("v", "V", "viridis", lo, hi, "v.ref")]}
    (tmp_path / "S1" / "fields.json").write_text(json.dumps(meta))
    base, stop = field_server(tmp_path)
    try:
        status, body = fetch(f"{base}/api/fields/S1/v.png")
        assert status == 200 and body == png
        np.testing.assert_allclose(field_layers.decode(body, lo, hi), values, atol=1e-4)
        assert Image.open(io.BytesIO(body)).mode == "RGBA"
        status, body = fetch(f"{base}/api/fields/S1")
        assert status == 200 and json.loads(body)["fields"][0]["encoding"] == "u16rg"
    finally:
        stop()


def write_scores(path):
    rows = [
        {"slide": s, "variant": v, "run": r, "model": m, "stage": stage, "fold_r0": fold, "pred_mean": p,
         "pred_r0": p, "pred_r1": p, "pred_r2": p}
        for s, stage, fold in (("S1", 0.0, 2), ("S2", 4.0, 0), ("OTHER", 1.0, 1))
        for v, r, m, p in (("comp", "sym", "togl", stage + 0.5), ("fm", "oneway", "gfl_values", stage - 0.25))
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_scores_api_omits_unknown_slides(tmp_path):
    from types import SimpleNamespace

    write_scores(tmp_path / "scores.csv")
    scores = serve.load_scores(tmp_path / "scores.csv")
    import threading
    from http.server import ThreadingHTTPServer

    cohort = SimpleNamespace(by_id={"S1": None, "S2": None, "S3": None})
    library = SimpleNamespace(get=lambda tissue, warm=True: cohort)
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(library, scores=scores))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        status, body = fetch(f"http://127.0.0.1:{server.server_address[1]}/api/scores?tissue=liver")
    finally:
        server.shutdown()
        server.server_close()
    assert status == 200
    got = json.loads(body)
    assert got["models"] == [{"variant": "comp", "run": "sym", "model": "togl"},
                             {"variant": "fm", "run": "oneway", "model": "gfl_values"}]
    assert set(got["rows"]) == {"S1", "S2"}  # OTHER is not shown, S3 has no scores
    assert got["rows"]["S1"] == {"stage": 0.0, "fold_r0": 2, "comp/sym/togl": 0.5, "fm/oneway/gfl_values": -0.25}
    base, stop = field_server(None)  # no --scores: the page hides its score controls on the 404
    try:
        assert fetch(f"{base}/api/scores")[0] == 404
    finally:
        stop()


def test_scores_option_must_be_a_file(tmp_path):
    with pytest.raises(SystemExit):
        serve.parse_args(["--scores", str(tmp_path / "missing.csv")])
    with pytest.raises(SystemExit):
        serve.parse_args(["--scores", str(tmp_path)])
    write_scores(tmp_path / "scores.csv")
    assert serve.parse_args(["--scores", str(tmp_path / "scores.csv")]).scores == tmp_path / "scores.csv"


def test_load_scores_refuses_a_table_without_its_columns(tmp_path):
    pd.DataFrame({"slide": ["S1"], "pred_mean": [1.0]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="variant"):
        serve.load_scores(tmp_path / "bad.csv")


def test_page_and_server_agree_on_the_api_version_which_names_the_fieldref_and_scores_endpoints():
    # The page needs /api/fieldref and /api/scores (API 5); a server started before them must be refused by the
    # page's version check ("stop it and start it again"), not degrade silently.
    import re
    from pathlib import Path

    app = (Path(serve.__file__).parent / "static" / "app.js").read_text()
    page = int(re.search(r"^const API = (\d+);", app, re.M).group(1))
    assert page == serve.API == 5
    assert "state.meta.api !== API" in app


def test_slide_list_groups_call_the_export_models_prediction_by_that_name():
    assert serve.label_export_prediction("stage 3 · fold 2 · predicted 2.7") == "stage 3 · fold 2 · export model 2.7"
    assert serve.label_export_prediction("stage 0 · fold 1 · predicted -0.2") == "stage 0 · fold 1 · export model -0.2"
    assert serve.label_export_prediction("stage 3 · fold 2 · export model 2.7") == "stage 3 · fold 2 · export model 2.7"
    assert serve.label_export_prediction("nodular") == "nodular"
    assert serve.label_export_prediction("") == ""


def test_address_keeps_hidden_cells():
    # "Show the cells" off is part of the view a copied address restores: fields.js reports it as cells=0 (absent
    # while shown), app.js writes it into the address and hands ?cells= back to fields.setState at load.
    from pathlib import Path

    static = Path(serve.__file__).parent / "static"
    fields_js = (static / "fields.js").read_text()
    app = (static / "app.js").read_text()
    assert 'cells: $("field-cells").checked ? null : 0' in fields_js
    assert 'function setState({ layer: name, scale, from, to, cells } = {})' in fields_js
    assert 'put("cells", field.cells);' in app
    assert 'if (PARAMS.has("cells")) fieldState.cells = PARAMS.get("cells");' in app
