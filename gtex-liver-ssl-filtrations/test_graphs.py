"""Tests of graphs.py. Run: sbatch --wait run_tests.sbatch test_graphs.py"""
import numpy as np

import graphs
import ssl_config as c


def test_train_slides_count():
    s = graphs.train_slides()
    assert len(s) == 514
    assert len(set(s)) == len(s)
    assert set(graphs.dev_slides()) <= set(s)


def _fixtures(tmp_path):
    # fm style: two pieces, 3x3 and 2x2, lattice coordinates ij, piece id tissue
    ij = np.array([(a, b) for a in range(3) for b in range(3)] + [(a, b) for a in range(2) for b in range(2)])
    tissue = np.array([1] * 9 + [2] * 4)
    key = {(p, a, b): n for n, (p, (a, b)) in enumerate(zip(tissue, ij))}
    e = [(n, key[(p, a + da, b + db)]) for n, (p, (a, b)) in enumerate(zip(tissue, ij))
         for da, db in ((0, 1), (1, 0)) if (p, a + da, b + db) in key]
    np.savez(tmp_path / "fm.npz", x=np.random.rand(13, 4).astype(np.float32), edge_index=np.array(e).T, ij=ij,
             tissue=tissue, origin=np.array([[1, 0, 0], [2, 0, 0]]), y=np.float32(2))
    rc = np.array([(a, b) for a in range(4) for b in range(4)])
    key = {(a, b): n for n, (a, b) in enumerate(rc)}
    e = [(n, key[(a + da, b + db)]) for n, (a, b) in enumerate(rc) for da, db in ((0, 1), (1, 0)) if (a + da, b + db) in key]
    np.savez(tmp_path / "comp.npz", x=np.random.rand(16, 3).astype(np.float32), edge_index=np.array(e).T, rc=rc,
             y=np.float32(1))


def test_load_both_formats(tmp_path, monkeypatch):
    _fixtures(tmp_path)
    monkeypatch.setattr(graphs, "graph_path", lambda slide, graph: tmp_path / f"{graph}.npz")
    for graph, n_pieces in (("fm", 2), ("comp", 1)):
        g = graphs.load_graph("S", graph)
        pairs = set(map(tuple, g.edge_index.T.tolist()))
        assert all((b, a) in pairs for a, b in pairs)
        assert len(set(g.piece.tolist())) == n_pieces
        assert g.pos.shape == (g.x.shape[0], 2)
        assert getattr(g, "y", None) is None
        assert g.edge_index8.shape[0] == 2 and g.border.shape[0] == g.x.shape[0]
    assert set(graphs.load_graph("S", "comp").piece.tolist()) == {0}


def test_dev_graph_paths():
    dev = graphs.dev_slides()[0]
    bench = sorted(set(graphs.train_slides()) - set(graphs.dev_slides()))[0]
    assert str(graphs.graph_path(dev, "fm")).startswith(str(c.OUT))
    assert str(graphs.graph_path(bench, "fm")).startswith(str(c.TOPO / "out"))
    assert str(graphs.graph_path(bench, "comp")).startswith(str(c.TOPO / "out" / "togl" / "graphs"))
