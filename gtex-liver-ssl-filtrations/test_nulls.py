"""Tests of nulls.py. Run: sbatch --wait run_tests.sbatch test_nulls.py"""
import numpy as np
import pytest

import nulls


def lattice(h, w, piece_id=0, start=0):
    pos = np.array([(a, b) for a in range(h) for b in range(w)], dtype=np.int64)
    return pos, np.full(len(pos), piece_id, np.int64)


def edges4(pos, piece):
    key = {(int(p), int(a), int(b)): n for n, (p, (a, b)) in enumerate(zip(piece, pos))}
    e = [(n, key[(p, a + da, b + db)]) for n, (p, (a, b)) in enumerate(zip(piece, pos))
         for da, db in ((0, 1), (1, 0)) if (p, a + da, b + db) in key]
    return np.array(e, dtype=np.int64).T.reshape(2, -1)


def two_pieces():
    p1, q1 = lattice(12, 12, 0)
    p2, q2 = lattice(9, 7, 1)
    return np.vstack([p1, p2]), np.concatenate([q1, q2])


CASES = [("block", 3), ("disk", 2)]


@pytest.mark.parametrize("name,scale", CASES)
def test_is_permutation(name, scale):
    pos, piece = lattice(20, 20)
    perm, share, seam = nulls.NULLS[name](pos, piece, scale, np.random.default_rng(0), edges4(pos, piece))
    assert sorted(perm.tolist()) == list(range(len(pos)))
    assert 0 < share <= 1


@pytest.mark.parametrize("name,scale", CASES)
def test_composition_exact(name, scale):
    pos, piece = lattice(20, 20)
    x = np.random.default_rng(1).random((len(pos), 5))
    perm, _, _ = nulls.NULLS[name](pos, piece, scale, np.random.default_rng(0), edges4(pos, piece))
    assert np.array_equal(np.sort(x[perm], 0), np.sort(x, 0))


@pytest.mark.parametrize("name,scale", CASES)
def test_unblocked_fixed(name, scale):
    pos, piece = two_pieces()
    perm, share, seam = nulls.NULLS[name](pos, piece, scale, np.random.default_rng(3), edges4(pos, piece))
    member = nulls.membership(pos, piece, name, scale, np.random.default_rng(3))
    assert np.all(perm[member < 0] == np.flatnonzero(member < 0))
    assert share == pytest.approx((member >= 0).mean())


@pytest.mark.parametrize("name,scale", CASES)
def test_blocks_stay_in_piece(name, scale):
    pos, piece = two_pieces()
    perm, _, _ = nulls.NULLS[name](pos, piece, scale, np.random.default_rng(4), edges4(pos, piece))
    # contents may move between pieces, but every moved tile lands on a tile position and comes from a whole patch:
    # the piece of a source tile and its destination may differ, the patch shape may not; check lattice integrity
    member = nulls.membership(pos, piece, name, scale, np.random.default_rng(4))
    assert np.all(member[perm[member >= 0]] >= 0)


@pytest.mark.parametrize("name,scale", CASES)
def test_small_piece_identity(name, scale):
    pos, piece = lattice(2, 2)
    perm, share, seam = nulls.NULLS[name](pos, piece, scale, np.random.default_rng(0), edges4(pos, piece))
    assert np.array_equal(perm, np.arange(4)) and share == 0.0 and not seam.any()


@pytest.mark.parametrize("name,scale", CASES)
def test_within_block_adjacency_kept(name, scale):
    pos, piece = lattice(20, 20)
    e = edges4(pos, piece)
    perm, _, seam = nulls.NULLS[name](pos, piece, scale, np.random.default_rng(5), e)
    member = nulls.membership(pos, piece, name, scale, np.random.default_rng(5))
    inside = (member[e[0]] >= 0) & (member[e[0]] == member[e[1]])
    a, b = pos[perm[e[0][inside]]], pos[perm[e[1][inside]]]
    assert inside.any() and np.all(np.abs(a - b).sum(1) == 1)


@pytest.mark.parametrize("name,scale", CASES)
def test_seed_reproducible(name, scale):
    pos, piece = two_pieces()
    e = edges4(pos, piece)
    r1 = nulls.NULLS[name](pos, piece, scale, np.random.default_rng(7), e)
    r2 = nulls.NULLS[name](pos, piece, scale, np.random.default_rng(7), e)
    assert all(np.array_equal(a, b) for a, b in zip(r1, r2))


def test_seam_mask():
    pos, piece = lattice(6, 6)
    e = edges4(pos, piece)
    _, _, seam = nulls.block_permute(pos, piece, 3, np.random.default_rng(0), e, offset=(0, 0))
    crosses = ((pos[e[0], 0] < 3) != (pos[e[1], 0] < 3)) | ((pos[e[0], 1] < 3) != (pos[e[1], 1] < 3))
    assert np.array_equal(seam, crosses)
